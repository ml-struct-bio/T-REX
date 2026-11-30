import json
from dataclasses import replace
import pytest
from trex.state_assessment import STATE_LABELS, parse_assessment, for_call, resolve
from trex.identity import archive_uuid, digest
from trex.schemas import LLMCallRecord, to_jsonable
from trex.archive import Archive
from trex.tests.fixtures.campaign_evidence import case_stalled


def response(label="rescue_rich", rationale="Completed observations support an executable redesign."):
    return json.dumps({"abstain":False,"cards":[],"state_label":label,"rationale":rationale})


@pytest.mark.parametrize("label", sorted(STATE_LABELS))
def test_six_labels_with_basis(label):
    assert parse_assessment(response(label))[0]["state_label"] == label


@pytest.mark.parametrize("label", [None, True, 1, [], {}, "strict_duplicate_collapse", "unknown"])
def test_bad_label_is_not_a_scientific_state(label):
    assert parse_assessment(response(label))[0] is None


def test_no_unstated_low_evidence_or_inner_json_recovery():
    assert parse_assessment('{"abstain":false,"cards":[]}')[0] is None
    assert parse_assessment('{"broken":' + response())[0] is None
    assert parse_assessment(response(rationale=""))[0] is None


def test_confidence_not_required_for_valid_planner_response():
    from trex.planner import _validate_schema
    from trex.tests.fixtures.planner_reply import planner_reply
    value=planner_reply(rationale="Propose a bounded route comparison.");del value["confidence"]
    assert _validate_schema(value)[0]
    # Assessment validation is independent of card/output acceptance.
    assert _validate_schema({**value,"state_label":True})[0]


def test_exact_call_roundtrip_and_no_latest_tick_substitution(tmp_path):
    archive=Archive(tmp_path)
    origin=archive_uuid(tmp_path,create=True)
    evidence=replace(case_stalled()[1],target_id="test_target",state_label=None,task_context={})
    archive.append(evidence)
    input_ref={"archive_id":origin,"kind":"evidence","local_id":evidence.tick_id,"row_sha256":digest(to_jsonable(evidence))}
    call=LLMCallRecord(call_id="planner-a",tick_id=evidence.tick_id,role="planner",
        model="test",model_digest=None,prompt_hash="test",latency_s=0.1,tokens_in=1,tokens_out=1,
        parse_status="ok",abstain=False,fallback_triggered=False,prompt_audit={"evidence_ref":input_ref},
        response_text=response())
    archive.append(call)
    value=for_call(call,origin)
    assert value["input_ref"]==input_ref
    assert resolve(archive,value["source_call"])==value
    later=replace(call,call_id="planner-b",response_text=response("productive"))
    archive.append(later)
    assert resolve(archive,value["source_call"])==value
    assert resolve(archive,{**value["source_call"],"row_sha256":"0"*64}) is None
    assert resolve(archive,{**value["source_call"],"call_id":"absent"}) is None
    assert list(archive.iter_records(type(evidence)))[-1].state_label is None


from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401


def test_current_snapshot_assessment_reaches_supervisor_and_every_packing_tier(ready_current_campaign):
    from trex.execution import campaign_runtime as runtime
    from trex.live_tick import _archived_evidence, _llm_call_record, _prompt_audit_snapshot
    from trex.supervisor import build_user_prompt
    from trex.llm import context_packing as packing
    from trex.llm import retention_policy
    adapter, evidence, hypothesis, candidate = ready_current_campaign
    evidence = replace(evidence,state_label=None)
    evidence = runtime.project_evidence(adapter,evidence,actions=[candidate],classified_results=[],spawning_actions={},slots=1)
    original = _archived_evidence(evidence)
    adapter.archive.append(original)
    before = to_jsonable(original)
    record = _llm_call_record("planner",tick_id=evidence.tick_id,cfg_model="test",
        prompt_text="fixed",raw_text=response(),valid=True,fail_reason=None,abstain=False,
        fallback=False,latency_s=0.1,usage={},prompt_audit=_prompt_audit_snapshot(evidence,role="planner"))
    adapter.archive.append(record)
    assessment = for_call(record,adapter.origin)
    assert assessment is not None
    assert resolve(Archive(adapter.archive.root),assessment["source_call"]) == assessment
    payload=json.loads(build_user_prompt(evidence,[hypothesis],[candidate],planner_assessment=assessment))
    assert "state_label" not in payload["evidence"]
    assert "state_label_basis" not in payload["evidence"]
    assert payload["planner_assessment"] == assessment
    assert not retention_policy.unclassified(payload)
    import copy
    for name, transform in packing.STEPS:
        shown=copy.deepcopy(payload)
        transform(shown)
        assert shown["planner_assessment"] == assessment, name
    assert to_jsonable(list(adapter.archive.iter_records(type(evidence)))[-1]) == before


def test_actual_planner_call_preserves_cards_when_label_is_invalid(monkeypatch,ready_current_campaign):
    from trex import planner
    from trex.execution import campaign_runtime as runtime
    from trex.tests.fixtures.supervisor_duplicate_priority import _fake_response
    from unittest.mock import MagicMock
    adapter,evidence,hypothesis,candidate=ready_current_campaign
    evidence=runtime.project_evidence(adapter,replace(evidence,state_label=None),actions=[],
        classified_results=[],spawning_actions={},slots=1)
    card={"description":"Test the measured route at another supported beam width.",
        "evidence_refs":["task_context.summary_ref"],"intent":"structural_improvement",
        "proposals":[{"method_family":"complexa_beam","config_delta":{"beam_width":4}}],
        "comparison_refs":[],"requested_observations":[]}
    obj={"abstain":False,"rationale":"Measurements are sparse; propose a bounded route comparison.",
         "cards":[card],"state_label":True}
    client=MagicMock();client.chat.return_value=_fake_response(json.dumps(obj))
    monkeypatch.setattr(planner,"create_client",lambda *a,**k:client)
    out=planner.call_planner(evidence,[],[],tick_id_int=1,
        cfg=planner.PlannerCallConfig(model="test",max_retries=0),available_families=["complexa_beam"])
    assert out.valid and len(out.cards)==1,(out.fail_reason,out.usage)
    assert out.state_label is None
    assert out.usage["state_assessment_error"] == "missing_or_invalid_state_label"
    assert not hasattr(out,"confidence")
    assert client.chat.call_count==1


def test_history_uses_exact_assessment_source_not_a_newer_same_tick_call(tmp_path):
    from trex.state_assessment import for_evidence
    archive=Archive(tmp_path);origin=archive_uuid(tmp_path,create=True)
    evidence=replace(case_stalled()[1],target_id="test_target",state_label=None,task_context={})
    archive.append(evidence)
    input_ref={"archive_id":origin,"kind":"evidence","local_id":evidence.tick_id,"row_sha256":digest(to_jsonable(evidence))}
    first=LLMCallRecord(call_id="chosen",tick_id=evidence.tick_id,role="planner",
        model="test",model_digest=None,prompt_hash="x",latency_s=0.1,tokens_in=1,tokens_out=1,
        parse_status="ok",abstain=False,fallback_triggered=False,
        prompt_audit={"evidence_ref":input_ref},response_text=response())
    later=replace(first,call_id="unchosen-newer",response_text=response("productive"))
    assessment=for_call(first,origin)
    review=replace(first,call_id="supervisor",role="supervisor",response_text="{}",
        prompt_audit={"evidence_ref":input_ref,"planner_assessment_source":assessment["source_call"]})
    assert for_evidence(evidence,origin,[first,later]) is None
    assert for_evidence(evidence,origin,[first,later,review]) == assessment
    from trex.state_assessment import index_calls_by_evidence
    other_revision = replace(first, prompt_audit={"evidence_ref": {**input_ref, "row_sha256": "0" * 64}})
    missing = replace(first, prompt_audit={})
    for rows, expected in (([other_revision, missing], None), ([first, later], None),
                           ([missing, other_revision, first, later, review], assessment)):
        assert for_evidence(evidence, origin, calls_by_ref=index_calls_by_evidence(rows)) == expected


def test_prompt_has_six_advisory_states_without_confidence_or_action_mandates(monkeypatch):
    from trex.planner import planner_system_prompt
    from trex.supervisor import supervisor_system_prompt
    for goal_profile in ("structural_campaign", "target_frame_campaign"):
        monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE",goal_profile)
        for build in (planner_system_prompt,supervisor_system_prompt):
            prompt=build()
            for label in STATE_LABELS:
                assert label + ":" in prompt
            assert "No label mandates a method, quota or stop." in prompt
            assert "confidence:number" not in prompt
            assert "confidence:float" not in prompt
            assert "strict_duplicate_collapse:" not in prompt


def test_tick_trajectory_preserves_assessment_and_basis(tmp_path):
    from trex.tick.archive_snapshot import build_recent_tick_trajectory
    archive=Archive(tmp_path);origin=archive_uuid(tmp_path,create=True)
    evidence=replace(case_stalled()[1],state_label=None,task_context={})
    ref={"archive_id":origin,"kind":"evidence","local_id":evidence.tick_id,
         "row_sha256":digest(to_jsonable(evidence))}
    record=LLMCallRecord(call_id="trajectory-source",tick_id=evidence.tick_id,role="planner",
        model="test",model_digest=None,prompt_hash="x",latency_s=.1,tokens_in=1,tokens_out=1,
        parse_status="ok",abstain=False,fallback_triggered=False,
        prompt_audit={"evidence_ref":ref},response_text=response())
    history=build_recent_tick_trajectory(prior_evidence=[evidence],actions=[],dispatch_records=[],
        llm_call_records=[record],archive_id=origin)
    assert history[0]["planner_assessment"]==for_call(record,origin)
    assert history[0]["planner_assessment"]["rationale"]

def test_reducer_preserves_observations_without_running_a_numeric_state_classifier(monkeypatch):
    from trex import evidence_reducer as reducer
    assert not hasattr(reducer, "classify_state")  # there is no numeric state classifier
    evidence=reducer.reduce_evidence(tick_id="unassessed",target_id="target",target_class="test",
        elapsed_wall_h=0.,remaining_wall_h=12.,pending_children=1,recorded_gpu_h_total=0.,
        all_results=[],window_results=[],run_su_count=0,run_su_count_delta=0,
        duplicate_fraction=None,near_miss_count=0,top_bin_share=None,enable_exemplars=False)
    assert evidence.state_label is None
    assert evidence.pending_children==1 and evidence.run_su_count==0
