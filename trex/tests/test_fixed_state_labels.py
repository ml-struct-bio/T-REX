"""One fixed six-state vocabulary, independent of presentation and stale external flags."""
from dataclasses import replace
import json
import pytest
from trex import campaign_contract, planner, supervisor
from trex.archive import Archive, _reconstruct
from trex.campaign.execution_policy import ExecutionConfig
from trex.context_profiles import PRESENTATION_FIELDS, PRESETS, preset_record
from trex.identity import archive_uuid
from trex.schemas import CandidateDecision, EvidenceSummary, StateLabel, SupervisorOutput, to_jsonable
from trex.state_assessment import STATE_LABELS, parse_assessment, for_call, resolve
from trex.tests.fixtures.campaign_control import campaign, bridge, built, action
from trex.tests.fixtures.campaign_evidence import case_stalled

EXPECTED={"low_evidence","productive","productive_duplicate","rescue_rich","stalled","deep_stall"}


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_presets_keep_four_other_dimensions_without_state_profile(preset):
    cfg=ExecutionConfig.parse({"tranche_config_path":"fixture-prepared.json","context_preset":preset})
    assert len(PRESENTATION_FIELDS)==len(PRESETS[preset])==4
    assert "state_label_profile" not in preset_record(cfg)["resolved"]
    assert "TREX_STATE_LABEL_PROFILE" not in cfg.environment()
    assert STATE_LABELS==EXPECTED


@pytest.mark.parametrize("value",["six_labels","seven_labels"])
def test_removed_authored_and_stored_profile_is_rejected(value,tmp_path):
    with pytest.raises((TypeError,ValueError)):
        ExecutionConfig.parse({"tranche_config_path":"fixture-prepared.json","state_label_profile":value})
    _,evidence=case_stalled()
    archive=Archive(tmp_path);archive.append(evidence)
    restored,=Archive(tmp_path).iter_records(EvidenceSummary)
    raw=to_jsonable(restored)
    assert raw==to_jsonable(evidence) and "state_label_profile" not in raw
    with pytest.raises((TypeError,ValueError)):
        _reconstruct(EvidenceSummary,{**raw,"state_label_profile":value})


@pytest.mark.parametrize("value",["six_labels","seven_labels","invalid"])
def test_external_retired_env_cannot_change_current_vocabulary(monkeypatch,value):
    monkeypatch.setenv("TREX_STATE_LABEL_PROFILE",value)
    assert STATE_LABELS==EXPECTED
    for label in sorted(EXPECTED):
        response=json.dumps({"abstain":True,"cards":[],"state_label":label,"rationale":"Assessment of the supplied evidence."})
        assert parse_assessment(response)[0]["state_label"]==label
    assert parse_assessment(json.dumps({"abstain":True,"cards":[],"state_label":"strict_duplicate_collapse","rationale":"unsupported"}))[0] is None


def test_six_labels_keep_supervisor_action_authority(campaign):
    _,evidence=campaign;hyp,candidate=built(evidence)
    decision=CandidateDecision(candidate.candidate_id,"explore",["evidence"],1,"Compare supported alternatives.")
    out=SupervisorOutput(True,False,None,{"exploit":0.,"rescue":0.,"explore":1.},
        [decision],"Compare alternatives.","",{"resolved_model_status":"verified"},actions=[action(evidence,candidate)])
    choices=[]
    for label in sorted(EXPECTED):
        ev=replace(evidence,state_label=label)
        candidates=campaign_contract.build_candidates([hyp],ev)
        assert candidates==[candidate]
        selected,audit=campaign_contract.select_launches(ev,candidates,out,slots=1,tick_id="t",fallback_reason=None)
        assert audit["clamp_log"]==[] and audit["quotas_final"]=={}
        assert campaign_contract.select_launches(ev,candidates,replace(out,actions=[]),slots=1,tick_id="t",fallback_reason=None)[0]==[]
        choices.append(selected)
    assert len(choices[0])==1 and all(x==choices[0] for x in choices)


def test_all_current_prompts_keep_six_definitions_across_retired_env_values(monkeypatch):
    for profile in ("structural_campaign", "target_frame_campaign"):
        monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE",profile)
        for build in (planner.planner_system_prompt,supervisor.supervisor_system_prompt):
            before=build()
            for value in ("six_labels","seven_labels","invalid"):
                monkeypatch.setenv("TREX_STATE_LABEL_PROFILE",value)
                assert build()==before
            for label in EXPECTED:assert label+":" in before
            assert "No label mandates a method, quota or stop." in before
