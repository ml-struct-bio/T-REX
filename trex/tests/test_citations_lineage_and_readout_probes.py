"""Read-only probes: citations, lineage, reply parsing, action references and readout.

Synthetic inputs; no provider/GPU/native model.
"""
import json,errno
from copy import deepcopy
from types import SimpleNamespace
from dataclasses import replace
import pytest
from trex.identity import RecordRef,digest
from trex.tests.fixtures.campaign_control import campaign,bridge,built,action,launch


def test_valid_typed_decision_citation_is_usable():
    from trex.supervisor import _drop_invalid_decision_citations
    from trex.evidence_refs import evidence_ref_allowed
    ref=RecordRef('11111111-1111-4111-8111-111111111111','result','r1',digest('row'))
    payload=json.dumps({'task_context':{'profile':'structural_campaign','detail_refs':[ref.to_dict()]}})
    raw={'candidate_decisions':[{'candidate_id':'c1','evidence_refs':[ref.to_dict()]}]}
    original=deepcopy(raw)
    out,drops,rejects=_drop_invalid_decision_citations(raw,payload,{ref.key})
    assert raw==original and not drops and not rejects
    print('typed_after_drop',out)
    assert evidence_ref_allowed(out['candidate_decisions'][0]['evidence_refs'][0],{ref.key})


def test_rfd4_lineage_is_supported_for_proton():
    from trex.proton.registry import _lineage
    source=SimpleNamespace(bins={},method_family='rfd4_proteina',parent_ids=['c1'])
    candidate=SimpleNamespace(method_family='rfd4_proteina',parent_result_id=None,candidate_id='c1')
    out=_lineage(None,source,{'c1':candidate})
    print('rfd4_lineage',out)
    assert out['status']=='campaign_de_novo_root'


@pytest.mark.parametrize('prefix,suffix',[('Explanation before JSON.\n',''),('Notes [brief]:\n',''),('','\nNotes {not JSON}.')])
def test_outer_json_accepts_plain_surrounding_prose(prefix,suffix):
    from trex.llm.response_objects import select
    obj={'cards':[]}
    selected,receipt=select(prefix+json.dumps(obj)+suffix,role='planner',validate=lambda x:True)
    print('prose',prefix,suffix,receipt)
    assert selected==obj


@pytest.mark.parametrize('malformed',[1,{},'bad'])
def test_malformed_action_reference_rejects_locally(campaign,malformed):
    from trex.execution.control_actions import apply_actions,ActionRejected
    adapter,evidence=campaign;_,c=built(evidence)
    a=action(evidence,c);a['reason_refs']=[malformed]
    try:
        apply_actions(adapter,evidence.task_context,[a],[c],decision_id='review-malformed',selected_launches=[launch(c)])
    except ActionRejected:
        return
    pytest.fail('malformed action must be locally rejected')


def test_unsettled_readout_writes_provisional(tmp_path,monkeypatch):
    from trex import campaign_entry as ce,final_su
    from trex.execution import cutoff
    (tmp_path/'archive').mkdir();(tmp_path/'controller_config.json').write_text(json.dumps({'completion_policy':cutoff.POLICY}))
    monkeypatch.setattr(cutoff,'read',lambda p:{'status':'unresolved_decision','reason':'fixture'})
    monkeypatch.setattr(ce,'check_runtime_executables',lambda *a,**k:None)
    (tmp_path/'runtime_executables.json').write_text(json.dumps({'executables':{'foldseek_binary':{'path':'unused'}}}))
    monkeypatch.setattr(final_su,'compute',lambda *a,**k:{'status':'provisional_cutoff','su':None})
    ce.readout(SimpleNamespace(run=str(tmp_path)))
    assert json.loads((tmp_path/'final_su.json').read_text())['status']=='provisional_cutoff'


def test_compact_question_keeps_full_decision_condition():
    from trex.decision_context import compact_question
    text='A'*245+' IF mouse affinity decreases, abandon this strategy.'
    out=compact_question({'description':text})
    print('question_lengths',len(text),len(out['description']))
    assert out['description']==text


def test_missing_route_cost_stays_unknown():
    from trex.evidence import route_ledger as rl
    from trex.tests.fixtures.decision_context_self_describing_view import _cand,_rec
    c=_cand('c','rfd4_proteina');r=_rec('r','rfd4_proteina',None)
    out=rl.build([r],{'r':c},{'c':c},{})
    row=rl.ledger_row(out['route_ledger'],rl.candidate_route_id(c))
    print('missing_cost',row['native_gpu_h'],out['family_route_accounting']['rfd4_proteina']['recorded_unit_costs'])
    assert row['native_gpu_h'] is None


def test_cpu_preparation_does_not_pre_reserve_future_gpu_work(tmp_path,monkeypatch):
    from trex.tests.fixtures.proton_lane_failure_boundaries import build_trimer,proton_python
    from trex.proton import preparation
    adapter,_,_=build_trimer(tmp_path,monkeypatch,proton={'limits':{'scope':'campaign','gpu_h':15.,'cpu_core_h':160.,'total_cpu_core_h':160.,'max_gpu_fraction':1.}})
    proton_python(adapter,tmp_path)
    state=adapter.ledger.read();state['spent_gpu_h']=state['total_gpu_h']
    out=preparation._budget_reason(adapter,state,preparation.settings(adapter.config),new_blocks=1)
    print('preparation_gate_at_zero_global_gpu_remaining',out)
    assert out is None


def test_shared_dependency_facts_do_not_carry_other_role_instruction():
    from trex.llm.lookup_dialogue import _shared_facts
    from trex.decision_dependencies import KEY
    context={'archive_id':'a','snapshot_id':'s','context_sha256':'h'}
    body={KEY:{'rows':[],'instruction':'Required evidence was added. Reconsider and return a new decision on this input; prior proposals are not approved.'}}
    shared={};_shared_facts(shared,context,body,remember=True)
    received=_shared_facts(shared,context,{})
    print('shared_bundle',received)
    assert 'instruction' not in received[KEY]


def test_failure_evidence_survives_transient_exists_error(tmp_path,monkeypatch):
    from pathlib import Path
    from trex.execution.failure_evidence import classify_worker_failure
    slot=SimpleNamespace(proc=SimpleNamespace(),out_dir=tmp_path)
    original=Path.is_file
    def fail(path):
        if path.name=='worker.log':raise OSError(errno.EIO,'synthetic transient read')
        return original(path)
    monkeypatch.setattr(Path,'is_file',fail)
    bins,artifacts=classify_worker_failure(slot,return_code=1,parser_error='synthetic parse failure')
    assert bins.get('failure_category')

import json
from types import SimpleNamespace
from trex.tests.fixtures.tranche_loop_async import harness,VALID


def test_supervisor_only_failure_does_not_restart_whole_planning(harness):
    harness.release.set()
    harness.calls['outcome']='nothing'
    harness.calls['summary']={**VALID,'supervisor':{'valid':False},'fallback_reason':'schema_fail:decision[0]:fixture'}
    loop=harness.make('sync')
    loop._iteration();loop._iteration()
    print('full_planning_ticks_with_unchanged_state',loop.round_id)
    assert loop.round_id==1


def test_effective_configuration_scope_reaches_record(tmp_path):
    from trex.execution.failure_evidence import bind_launch_configuration, launch_configuration
    from trex.campaign.runtime.worker import WorkerSlot
    from trex.schemas import ActionCandidate
    candidate = ActionCandidate('C-scope', [], None, 'complexa_beam', {'beam_width': 2})
    slot = WorkerSlot(0, '0', proc=SimpleNamespace(), cand=candidate, out_dir=tmp_path,
                      tick_id='T-scope', launched_at=100.)
    metadata={'candidate_id':candidate.candidate_id,
              'requested_config':{'beam_width':2},'effective_config':{'beam_width':2},
              'effective_config_scope':'explicit overrides only; omitted parameters inherit pinned native config',
              'initial_default_profile':{'name':'source-profile'}}
    (tmp_path/'launch_configuration.json').write_text(json.dumps(metadata))
    bind_launch_configuration(slot)
    bins,artifacts=launch_configuration(slot)
    body=json.loads(bins['effective_launch_config'])
    print('recorded_effective_config',body,'raw_artifact',artifacts)
    assert body.get('effective_config_scope')==metadata['effective_config_scope']
