"""One stored evaluation-state owner with exact lookup and common role views."""
from copy import deepcopy
from dataclasses import replace
import json,socket
import pytest
from trex import planner,supervisor,decision_memory,live_tick
from trex.archive import Archive
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import EvidenceSummary,to_jsonable
from trex.execution import campaign_runtime as runtime
from trex.execution.tranche_controller import TrancheController
from trex.execution.control_actions import apply_actions
from trex.tests.fixtures.campaign_control import bridge,campaign,action,launch
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.route_snapshot_consistency import _prepared_case
from trex.tests.fixtures.planner_parsing import _empty_evidence

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args,**kwargs):raise AssertionError("No network in the owner regression")
    monkeypatch.setattr(socket.socket,"connect",deny)
    monkeypatch.setattr(socket,"create_connection",deny)

@pytest.mark.parametrize("old",["unknown_evidence_field","evaluation_tranches"])
def test_current_record_names_have_no_old_alias(old):
    raw=to_jsonable(_empty_evidence())
    assert {"evaluation_state","task_context"}<=raw.keys()
    assert old not in raw and not hasattr(_empty_evidence(),old)
    with pytest.raises(ValueError,match="Unexpected EvidenceSummary fields"):
        _reconstruct(EvidenceSummary,{**raw,old:{}})

@pytest.mark.parametrize("goals",[[],[{"id":"selectivity","description":"Compare configured target states using the same binder."}]])
@pytest.mark.parametrize("reopen",[False,True])
def test_one_archived_owner_is_used_by_lookup_roles_packing_and_feedback(campaign,target_campaign,goals,reopen):
    def configure(name):return target_campaign(name,goals=goals)
    adapter,candidate,old_snapshots,records,spawning,prepared=_prepared_case(campaign,configure)
    context=prepared.task_context
    source=runtime.resolve_context_refs(adapter,context,[context["summary_ref"]])[0]["row"]
    assert prepared.evaluation_state==context["evaluation_state"]==source["evaluation_state"]
    assert "task_context" not in source
    assert "measurement_coverage" not in context["parent_supply"]
    original=deepcopy(to_jsonable(prepared))
    archived=live_tick._archived_evidence(prepared)
    assert to_jsonable(prepared)==original
    assert archived.evaluation_state==prepared.evaluation_state
    assert "evaluation_state" not in archived.task_context
    assert archived.task_context["summary_ref"]==context["summary_ref"]
    assert archived.task_context["archive_form"]["omitted"]["evaluation_state"]["sha256"]==digest(prepared.evaluation_state)
    adapter.archive.append(archived)
    loaded=list(Archive(adapter.archive.root).iter_records(EvidenceSummary))[-1]
    assert loaded==archived
    previous=decision_memory.previous_context(adapter,replace(prepared,tick_id="next-review"))
    assert previous==loaded.task_context
    assert runtime.decision_focus(adapter,prepared,context,previous=context,scan=False)==runtime.decision_focus(adapter,prepared,context,previous=previous,scan=False)
    from trex.evidence_pages import verify_page
    request={"ref":context["summary_ref"],"field":"evaluation_state","offset":0,"limit":16}
    page=runtime.resolve_context_refs(adapter,context,[request])[0]
    verify_page(page,context["snapshot_id"],request)
    assert page["data"]=={k:source["evaluation_state"][k] for k in sorted(source["evaluation_state"])[:16]}
    for role in ("planner","supervisor"):
        body=json.loads(planner.build_user_prompt(prepared,[],[]) if role=="planner" else supervisor.build_user_prompt(prepared,[],[]))
        assert "evaluation_state" not in body["evidence"]
        assert "evaluation_state" in body["task_context"]
        assert "measurement_coverage" not in body["task_context"].get("parent_supply",{})
        from trex.llm.context_packing import STEPS
        expected={k:source["evaluation_state"][k] for k in ("spent_gpu_h","reserved_gpu_h","total_gpu_h")}
        for name,reduce in STEPS:
            reduce(body)
            actual=body["task_context"]["evaluation_state"]
            assert {k:actual.get(k) for k in expected}==expected,name
            assert body["task_context"]["summary_ref"]==context["summary_ref"],name
    if reopen:
        frozen=adapter.archive.root/"tranche_controller_config.json"
        adapter=TrancheController(Archive(adapter.archive.root),target=adapter.target,target_pdb=adapter.target_pdb,config=json.loads(frozen.read_text()))
    assert runtime.resolve_context_refs(adapter,context,[context["summary_ref"]])[0]["row"]==source
    second=replace(candidate,candidate_id="owner-regression-second")
    adapter.archive.append(second)
    apply_actions(adapter,context,[action(prepared,second,budget=.5)],[second],decision_id="owner-regression-later",selected_launches=[launch(second)])
    adapter.observe_generation(second,cumulative_gpu_h=.5,final=True)
    assert adapter.ledger.summary()["spent_gpu_h"]>source["evaluation_state"]["spent_gpu_h"]
    assert runtime.resolve_context_refs(adapter,context,[context["summary_ref"]])[0]["row"]==source
    assert loaded.evaluation_state==source["evaluation_state"]
    assert all((adapter.archive.root/"evidence_snapshots"/name).read_bytes()==value for name,value in old_snapshots.items())


def test_actual_tick_archives_one_owner_after_both_roles(campaign,target_campaign,monkeypatch):
    from trex.tests.fixtures.route_snapshot_consistency import _record_settled_parent_route,_config
    from trex.schemas import PlannerOutput,SupervisorOutput
    adapter,candidate,old_snapshots=_record_settled_parent_route(campaign)
    target_campaign(adapter.target.target_id)
    seen=[]
    def planner_answer(evidence,**kwargs):
        seen.append(evidence)
        return PlannerOutput(True,True,None,[],"Keep existing work.","{}",{"resolved_model_status":"verified"})
    def supervisor_answer(evidence,hypotheses,candidates,**kwargs):
        seen.append(evidence)
        return SupervisorOutput(True,True,None,{},[],"Keep existing work.","{}",{"resolved_model_status":"verified"},[])
    monkeypatch.setattr(live_tick,"call_planner",planner_answer)
    monkeypatch.setattr(live_tick,"call_supervisor",supervisor_answer)
    live_tick.run_live_tick(adapter.archive,adapter.target,tick_id="owner-actual-tick",tick_id_int=2,elapsed_wall_h=.01,remaining_wall_h=1.,available_slots_override=1,cfg=_config())
    assert len(seen)==2
    stored=list(Archive(adapter.archive.root).iter_records(EvidenceSummary))[-1]
    assert stored.evaluation_state==seen[0].evaluation_state==seen[1].evaluation_state
    assert "evaluation_state" not in stored.task_context
    assert stored.task_context["summary_ref"]==seen[0].task_context["summary_ref"]
    source=runtime.resolve_context_refs(adapter,seen[0].task_context,[stored.task_context["summary_ref"]])[0]["row"]
    assert source["evaluation_state"]==stored.evaluation_state
