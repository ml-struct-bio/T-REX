"""Measured values retain their exact setup through the shared role boundaries."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from trex import planner, supervisor
from trex.decision_context import compact_row, row_stub
from trex.evaluation_policy import record_binding
from trex.evidence import route_ledger as routes
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.llm import context_packing as packing, row_priority
from trex.method_view import merge_method_view
from trex.schemas import to_jsonable
from trex.evidence.recent_window import bounds
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign
from trex.tests.fixtures.exact_recent_routes import pair, NOW


def cases():
    out=[]
    for name,beam,parent,revision in (("A",4,None,None),("B",16,None,None),
                                      ("C",4,"P","a"*64),("D",4,"P","b"*64)):
        action,native,evaluation=pair(name,NOW-10,beam=beam,parent=parent,cluster=name)
        if parent:
            action=replace(action,intent_contract={"execution_parent_ref":{
                "archive_id":"parent-archive","kind":"result","local_id":parent,"row_sha256":revision}})
        native=replace(native,metrics={"complexa_native_ipTM":.62},bins={**native.bins,
            "effective_launch_config":json.dumps({"effective_config":{"beam_width":8,"nsteps":200}})})
        out.append((action,native,evaluation))
    return out


def test_exact_setup_parent_revision_and_canonical_lineage(monkeypatch):
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE",STRUCTURAL_BINDER_PROFILE)
    rows=cases();records=[r for a,g,e in rows for r in (g,e)]
    spawning={g.result_id:a for a,g,e in rows};candidates={a.candidate_id:a for a,g,e in rows}
    ledger=routes.build(records,spawning,candidates,{})["route_ledger"]
    before=deepcopy((records,candidates,ledger))
    by_id={r.result_id:r for r in records};ids=[]
    for action,native,evaluation in rows:
        rid=routes.result_route_id(native,by_id,spawning,ledger)
        assert rid==routes.result_route_id(evaluation,by_id,spawning,ledger)
        assert rid==routes.candidate_route_id(action)
        assert routes.ledger_row(ledger,rid)["config"]==action.config_delta
        ids.append(rid)
    assert len(set(ids))==4
    assert (records,candidates,ledger)==before
    # A redesign stays with its own setup, not its parent's generating family.
    parent=rows[0][1]
    action=replace(rows[1][0],method_family="proteinmpnn_redesign",parent_result_id=parent.result_id)
    child=replace(rows[1][1],method_family=action.method_family)
    records=[parent,child];spawning={parent.result_id:rows[0][0],child.result_id:action}
    ledger=routes.build(records,spawning,{action.candidate_id:action},{})["route_ledger"]
    assert routes.result_route_id(child,{r.result_id:r for r in records},spawning,ledger)==routes.candidate_route_id(action)


@pytest.mark.parametrize("case",["missing_candidate","wrong_family","missing_route","wrong_config","wrong_parent","observation","intentional_refold"])
def test_unavailable_or_noncanonical_routes_never_join_a_similar_setup(monkeypatch,case):
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE",STRUCTURAL_BINDER_PROFILE)
    action,native,evaluation=cases()[0]
    spawning={native.result_id:action}
    ledger=routes.build([native,evaluation],spawning,{action.candidate_id:action},{})["route_ledger"]
    record=native
    if case=="missing_candidate":spawning={}
    elif case=="wrong_family":spawning[native.result_id]=replace(action,method_family="complexa_mcts")
    elif case=="missing_route":ledger={**ledger,"routes":{}}
    elif case in {"wrong_config","wrong_parent"}:
        ledger=deepcopy(ledger);rid=routes.candidate_route_id(action)
        name="config" if case=="wrong_config" else "execution_scope"
        ledger["routes"][rid][ledger["columns"].index(name)]={"unexpected":"different"}
    elif case=="observation":record=replace(native,method_family="observation_esmfold2_fast")
    else:record=replace(evaluation,bins={**evaluation.bins,"refilter_role":"parent_model_refold"})
    assert routes.result_route_id(record,{native.result_id:native,evaluation.result_id:evaluation},spawning,ledger) is None


@pytest.mark.parametrize("role",["planner","supervisor"])
def test_actual_role_rows_packing_and_metric_meaning(ready_current_campaign,role):
    adapter,evidence,hypothesis,candidate=ready_current_campaign
    records=[];spawning={};actions=[candidate]
    for action,native,evaluation in cases():
        action=replace(action,hypothesis_refs=candidate.hypothesis_refs)
        native=replace(native,target_id=evidence.target_id)
        evaluation=replace(evaluation,target_id=evidence.target_id,
            bins={**evaluation.bins,**record_binding(adapter.evaluation_policy)})
        for row in (action,native,evaluation):adapter.archive.append(row)
        records.extend([native,evaluation]);spawning[native.result_id]=action;actions.append(action)
    projected=runtime.project_evidence(adapter,evidence,actions=actions,classified_results=records,
        spawning_actions=spawning,slots=1)
    body=json.loads(planner.build_user_prompt(projected,[to_jsonable(hypothesis)],[]) if role=="planner" else
        supervisor.build_user_prompt(projected,[hypothesis],[candidate]))
    context=projected.task_context
    expected={row["ref"]["local_id"]:row["route_id"] for row in context["input_rows"]}
    assert len(set(expected.values()))==4 and None not in expected.values()
    for row in context["input_rows"]:
        # Presentation forms carry one relation, not copied setup fields.
        for small in (compact_row(row,"fixture"),row_stub(row)):
            assert small["route_id"]==expected[row["ref"]["local_id"]]
            assert small["metrics"]==row["metrics"]
            assert "requested_config" not in small
        indexed=row_priority.index_entry(row,"newest")
        assert indexed[row_priority.INDEX_COLUMNS.index("route_id")]==row["route_id"]
    page_ref=context["context_indexes"]["input_rows"]
    page=runtime.load_snapshot(adapter,context["snapshot_id"]).resolve(runtime.RecordRef(**page_ref))
    assert {item["ref"]["local_id"]:item["route_id"] for item in page["items"]}==expected
    # A route outside a display cap remains in the frozen summary row.
    capped=routes.view(projected.route_ledger,1)
    omitted=next(rid for rid in expected.values() if rid not in capped["routes"])
    summary=runtime.load_snapshot(adapter,context["snapshot_id"]).resolve(runtime.RecordRef(**context["summary_ref"]))
    assert routes.ledger_row(summary["route_ledger"],omitted) is not None
    # Metric explanations remain in the method owner, once, through every packing step.
    for name,step in [("initial",lambda _:None),*packing.STEPS]:
        step(body)
        wire=json.dumps(body)
        assert wire.count("complexa_native_ipTM: Complexa af2folding")==1,name
        for value in body.get("task_context",{}).get("input_rows",[]):
            assert value["route_id"]==expected[value["ref"]["local_id"]],name
        index=body.get("task_context",{}).get("input_row_index") or {}
        for value in index.get("rows",[]):
            assert value[row_priority.INDEX_COLUMNS.index("route_id")]==expected[value[0]],name
    # Source records are unmodified; computed route identity belongs to presentation.
    ref=context["input_rows"][0]["ref"]
    raw=runtime.load_snapshot(adapter,context["snapshot_id"]).resolve(runtime.RecordRef(**ref))
    assert "route_id" not in raw
    assert digest(raw)==ref["row_sha256"]
    assert raw["metrics"]==next(r.metrics for r in records if r.result_id==ref["local_id"])


def test_native_meaning_is_shared_idempotent_and_does_not_change_other_families():
    from trex.output_parsers.native_metrics import COMPLEXA_FAMILIES
    source={"methods":{family:{"outputs":"Native results"} for family in (*COMPLEXA_FAMILIES,"custom")}}
    before=deepcopy(source);view=merge_method_view(source)
    assert source==before and merge_method_view(view)==view
    for family in COMPLEXA_FAMILIES:
        text=view["methods"][family]["outputs"]
        assert text.count("complexa_native_ipTM:")==1
        assert "range 0-1, higher is preferred" in text
        assert "normalized PAE/(31 angstrom)" in text
    assert view["methods"]["custom"]==before["methods"]["custom"]


@pytest.mark.parametrize("supplied",[False,True])
def test_omitted_mapping_and_explicit_mapping_have_identical_results(ready_current_campaign,supplied):
    adapter,evidence,hypothesis,candidate=ready_current_campaign
    action,native,evaluation=cases()[0]
    action=replace(action,hypothesis_refs=candidate.hypothesis_refs)
    native=replace(native,target_id=evidence.target_id)
    evaluation=replace(evaluation,target_id=evidence.target_id,
        bins={**evaluation.bins,**record_binding(adapter.evaluation_policy)})
    for row in (action,native,evaluation):adapter.archive.append(row)
    evidence=replace(evidence,route_ledger={"recent_window":bounds(NOW,.5)})
    records=[native,evaluation]
    explicit=runtime.project_evidence(adapter,evidence,classified_results=records,
        spawning_actions={native.result_id:action})
    options={"spawning_actions":{native.result_id:action}} if supplied else {}
    actual=runtime.project_evidence(adapter,evidence,classified_results=iter(records),**options)
    assert actual.route_ledger==explicit.route_ledger
    assert actual.family_route_accounting==explicit.family_route_accounting
    assert {row["route_id"] for row in actual.task_context["input_rows"]}=={routes.candidate_route_id(action)}
    # Supplying no association explicitly stays distinct from omitting an optional input.
    empty=runtime.project_evidence(adapter,evidence,classified_results=records,spawning_actions={})
    assert all(row["route_id"] is None for row in empty.task_context["input_rows"])


def test_observation_and_intentional_refold_keep_provenance_without_generator_route(ready_current_campaign):
    adapter,evidence,hypothesis,candidate=ready_current_campaign
    action,native,evaluation=cases()[0]
    action=replace(action,hypothesis_refs=candidate.hypothesis_refs)
    native=replace(native,target_id=evidence.target_id)
    evaluation=replace(evaluation,target_id=evidence.target_id,
        bins={**evaluation.bins,**record_binding(adapter.evaluation_policy)})
    observation_action=replace(action,candidate_id="C-observation",method_family="observation_esmfold2_fast",
        config_delta={"observation_id":"observed-binder"},parent_result_id=native.result_id)
    observation=replace(native,result_id="O",method_family=observation_action.method_family,
        parent_ids=[observation_action.candidate_id,native.result_id],metrics={"observation_esmfold2_fast_pLDDT":86.},
        bins={"observation_id":"observed-binder","role":"advisory_observation"})
    refold_action=replace(action,candidate_id="C-refold",method_family="structure_refilter",parent_result_id=native.result_id,
        intent_contract={"refilter_role":"parent_model_refold"})
    refold=replace(evaluation,result_id="F",parent_ids=[refold_action.candidate_id,native.result_id],
        bins={**evaluation.bins,"refilter_role":"parent_model_refold"})
    for row in (action,native,evaluation,observation_action,observation,refold_action,refold):adapter.archive.append(row)
    actual=runtime.project_evidence(adapter,evidence,classified_results=[native,evaluation,observation,refold])
    context=actual.task_context
    rows={row["ref"]["local_id"]:row for row in context["input_rows"]}
    assert rows[native.result_id]["route_id"]==rows[evaluation.result_id]["route_id"]==routes.candidate_route_id(action)
    pages=runtime.load_snapshot(adapter,context["snapshot_id"]).resolve(runtime.RecordRef(**context["context_indexes"]["input_rows"]))
    indexed={item["ref"]["local_id"]:item for item in pages["items"]}
    for record in (observation,refold):
        row=rows[record.result_id]
        assert "route_id" not in row and "route_id" not in indexed[record.result_id]
        for form in (compact_row(row,"fixture"),row_stub(row)):
            assert "route_id" not in form and form["metrics"]==record.metrics
        source=runtime.load_snapshot(adapter,context["snapshot_id"]).resolve(runtime.RecordRef(**row["ref"]))
        assert source==to_jsonable(record)
        assert digest(source)==row["ref"]["row_sha256"]
