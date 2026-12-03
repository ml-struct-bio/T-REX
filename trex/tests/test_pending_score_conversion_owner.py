"""One pending-parent producer feeds exact route views and checkpoint monitoring.

Synthetic CPU records exercise ownership and transport, not predictor quality.
"""
from copy import deepcopy
from dataclasses import fields, replace
import json

import pytest

from trex import controller, planner, supervisor
from trex.archive import Archive, _reconstruct
from trex.evidence import route_ledger
from trex.evidence_reducer import build_route_values
from trex.execution import campaign_runtime as runtime
from trex.llm import context_packing as packing
from trex.schemas import ActionCandidate, EvidenceSummary, ResultRecord, to_jsonable
from trex.score_conversion import pending_score_conversion_parents
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401


def parent(tmp_path, rid="P", candidate_id="G", *, config=None, execution_parent=None, promising=True):
    pdb=tmp_path/(rid+".pdb")
    pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C  \nEND\n")
    record=ResultRecord(rid,[candidate_id],"t","complexa_beam",
        {"complexa_native_pLDDT":95.,"complexa_native_iPAE":.15,"complexa_native_binder_scRMSD":1.}
        if promising else {},.2,"ok",artifacts={"pdb_path":str(pdb)})
    action=ActionCandidate(candidate_id,[],execution_parent,"complexa_beam",config or {"beam_width":4,"nsteps":200})
    return record,action


def evaluation(record, *, link="source", status="ok", role="canonical_score_conversion"):
    action=ActionCandidate("candidate_eval",[],record.result_id,"structure_refilter",{},refilter_role=role)
    result=ResultRecord("E",[action.candidate_id]+([record.result_id] if link=="parent_ids" else []),
        record.target_id,"structure_refilter",{"pLDDT":92.,"iPAE":.2,"binder_scRMSD":1.}
        if status=="ok" else {},.1,status,bins={"refilter_role":role,
        **({"refilter_source":record.result_id} if link=="source" else {})})
    return result,action


@pytest.mark.parametrize("link",["source","parent_ids","action"])
@pytest.mark.parametrize("status",["ok","nonzero_exit","interrupted"])
def test_returned_attempt_uses_explicit_parent_even_when_failed(tmp_path,link,status):
    record,gen=parent(tmp_path)
    child,action=evaluation(record,link=link,status=status)
    spawning={record.result_id:gen,**({child.result_id:action} if link=="action" else {})}
    before=deepcopy(to_jsonable([record,child]))
    assert pending_score_conversion_parents([record],{record.result_id:gen})=={record.result_id:True}
    assert pending_score_conversion_parents([record,child],spawning)=={}
    assert to_jsonable([record,child])==before
    assert child.exit_status==status  # A failed returned attempt never becomes success.


@pytest.mark.parametrize("role",["parent_model_refold",None])
def test_other_role_or_missing_parent_never_clears_unrelated_candidate(tmp_path,role):
    record,gen=parent(tmp_path)
    child,action=evaluation(record,link="action",role=role or "canonical_score_conversion")
    if role is None:action=replace(action,parent_result_id="missing-parent")
    assert pending_score_conversion_parents([record,child],{record.result_id:gen,child.result_id:action})=={record.result_id:True}


@pytest.mark.parametrize("kind",["missing","directory","folder_only","failed","already_canonical"])
def test_pending_requires_the_exact_usable_generated_artifact(tmp_path,kind):
    record,action=parent(tmp_path)
    if kind=="missing":(tmp_path/"P.pdb").unlink()
    if kind=="directory":record=replace(record,artifacts={"pdb_path":str(tmp_path)})
    if kind=="folder_only":record=replace(record,artifacts={"pdb_dir":str(tmp_path)})
    if kind=="failed":record=replace(record,exit_status="no_artifacts")
    if kind=="already_canonical":record=replace(record,metrics={"pLDDT":92.,"iPAE":.2,"binder_scRMSD":1.})
    assert pending_score_conversion_parents([record],{record.result_id:action})=={}


def test_route_builders_share_result_membership_without_merging_input_scopes(tmp_path):
    first,a=parent(tmp_path,"P1","G1",execution_parent="input-one")
    second,b=parent(tmp_path,"P2","G2",execution_parent="input-two",promising=False)
    records=[first,second];spawning={first.result_id:a,second.result_id:b}
    pending=pending_score_conversion_parents(records,spawning)
    assert pending=={"P1":True,"P2":False}
    data=route_ledger.build(records,spawning,{a.candidate_id:a,b.candidate_id:b},{})
    rid1,rid2=route_ledger.candidate_route_id(a),route_ledger.candidate_route_id(b)
    assert rid1!=rid2
    one,two=[route_ledger.ledger_row(data['route_ledger'],rid) for rid in (rid1,rid2)]
    assert one['pending_score_conversion_count']==two['pending_score_conversion_count']==1
    assert one['pending_promising_score_conversion_count']==1 and two['pending_promising_score_conversion_count']==0
    values=build_route_values(records,records,spawning)
    family=next(v for v in values if v.scope=='family' and v.family=='complexa_beam')
    assert family.pending_score_conversion_count==len(pending)==2
    assert family.pending_promising_score_conversion_count==sum(pending.values())==1
    # Route-value strategies and parent-bound ledger routes have different scopes.
    # Each groups the same explicit result IDs; neither joins on config alone.
    found=route_ledger.query_routes(data['route_ledger'],{'route_id':rid2},limit=1)
    assert found['rows'][0]['row']['pending_promising_score_conversion_count']==0
    capped=route_ledger.view(data['route_ledger'],1)
    assert capped['omitted_routes']['pending_score_conversion_count']==1


def test_controller_uses_same_pool_without_reading_dispatch_history_or_full_route_table(tmp_path,monkeypatch):
    record,action=parent(tmp_path)
    archive=Archive(tmp_path/'archive');archive.append(action);archive.append(record)
    from trex import score_conversion
    actual=score_conversion.pending_score_conversion_parents;seen=[]
    def producer(*args):
        result=actual(*args);seen.append(result);return result
    monkeypatch.setattr(score_conversion,'pending_score_conversion_parents',producer)
    original=archive.iter_records
    def reads(cls,*args,**kwargs):
        assert cls in (ActionCandidate,ResultRecord)
        return original(cls,*args,**kwargs)
    monkeypatch.setattr(archive,'iter_records',reads)
    def forbidden(*a,**kw):raise AssertionError('Cheap monitoring must not build full route/cost tables')
    monkeypatch.setattr(route_ledger,'build',forbidden)
    assert controller._high_value_score_conversion_pending(archive) and seen==[{'P':True}]
    child,score=evaluation(record,link='parent_ids',status='nonzero_exit')
    archive.append(score);archive.append(child)
    assert not controller._high_value_score_conversion_pending(archive)
    assert seen[-1]=={}


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_pending_counts_reach_both_roles_and_exact_frozen_row(ready_current_campaign,tmp_path,role):
    adapter,evidence,hypothesis,candidate=ready_current_campaign
    record,_=parent(tmp_path,candidate_id=candidate.candidate_id)
    record=replace(record,target_id=adapter.target.target_id)
    original=deepcopy(to_jsonable(record))
    evidence=runtime.project_evidence(adapter,evidence,actions=[candidate],classified_results=[record],
        spawning_actions={record.result_id:candidate},slots=1)
    raw=to_jsonable(evidence);rid=route_ledger.candidate_route_id(candidate)
    row=route_ledger.ledger_row(raw['route_ledger'],rid)
    assert row['pending_score_conversion_count']==row['pending_promising_score_conversion_count']==1
    body=json.loads(planner.build_user_prompt(evidence,[to_jsonable(hypothesis)],[]) if role=='planner'
        else supervisor.build_user_prompt(evidence,[hypothesis],[candidate]))
    assert 'diagnostic_chain_backlog' not in json.dumps(body) and 'score_conversion_backlog' not in json.dumps(body)
    shown=route_ledger.ledger_row(body['evidence']['route_ledger'],rid)
    assert shown['pending_score_conversion_count']==1 and shown['pending_promising_score_conversion_count']==1
    ref=evidence.task_context['summary_ref']
    for name,step in packing.STEPS:
        step(body)
        # A retained row retains its columns; extreme packing keeps the exact summary_ref.
        ledger=body.get('evidence',{}).get('route_ledger')
        if ledger and rid in ledger.get('routes',{}):
            assert route_ledger.ledger_row(ledger,rid)['pending_score_conversion_count']==1,name
        assert body['task_context']['summary_ref']==ref,name
    adapter.archive.append(evidence)
    restored,=Archive(adapter.archive.root).iter_records(EvidenceSummary)
    assert 'diagnostic_chain_backlog' not in to_jsonable(restored)
    source={'row':runtime.load_snapshot(adapter,evidence.task_context['snapshot_id']).resolve(runtime.RecordRef(**ref))}
    assert route_ledger.ledger_row(source['row']['route_ledger'],rid)==row
    assert to_jsonable(record)==original
    with pytest.raises((ValueError,TypeError)):
        _reconstruct(EvidenceSummary,{**to_jsonable(restored),'diagnostic_chain_backlog':{}})
    assert 'diagnostic_chain_backlog' not in {f.name for f in fields(EvidenceSummary)}


def test_boltzgen_is_not_an_executable_or_authored_backend():
    from trex.capability_registry import default_registry,compute_eval_budget,eval_budget_cap
    from trex.methods.registry import MethodRegistry
    from trex.execution.result_processing import OutputParserRegistry
    from trex.campaign.models import BackendPaths
    from trex.campaign.runtime.paths import RuntimePaths
    assert default_registry().get('boltzgen') is None
    registry=MethodRegistry.discover()
    assert 'boltzgen' not in registry.specs and all(card.family!='boltzgen' for card in registry.cards)
    assert compute_eval_budget('boltzgen',{})>eval_budget_cap('boltzgen')
    assert 'boltzgen' not in {f.name for f in fields(OutputParserRegistry)}
    for cls in (BackendPaths,RuntimePaths):
        assert not any(f.name.startswith('boltzgen') for f in fields(cls))
