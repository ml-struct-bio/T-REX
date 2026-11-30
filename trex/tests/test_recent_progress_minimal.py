"""One common wall-time window and two existing progress signals."""
from dataclasses import fields, replace
from types import SimpleNamespace
import json
import pytest
from trex.execution.tranche_controller import CONFIG_OPTIONS, recent_window_h
from trex.schemas import EvidenceSummary, to_jsonable
from trex.record_reconstruction import _reconstruct
from trex.tests.fixtures.planner_parsing import _empty_evidence
from trex.tests.fixtures.campaign_control import bridge, campaign

REMOVED = tuple("strict_su_live_recent_" + suffix for suffix in ("count", "status", "coverage", "n"))

@pytest.mark.parametrize("value", [True, False, None, 0, -.5, float("inf"), float("nan"), "0.5"])
def test_invalid_recent_window_does_not_get_silently_repaired(value):
    with pytest.raises(ValueError):
        recent_window_h({"recent_window_h": value})

def test_default_and_authored_recent_window_share_one_configuration():
    assert recent_window_h({}) == CONFIG_OPTIONS['recent_window_h']['default'] == 1.5
    for value in (.25,1,2.):
        assert recent_window_h({'recent_window_h':value})==value

@pytest.mark.parametrize("key", REMOVED)
def test_removed_occupancy_is_not_a_hidden_archive_owner(key):
    raw = to_jsonable(_empty_evidence())
    assert key not in raw and key not in {f.name for f in fields(EvidenceSummary)}
    with pytest.raises(ValueError, match="Unexpected EvidenceSummary fields"):
        _reconstruct(EvidenceSummary, {**raw, key: 999})

@pytest.mark.parametrize("bridge", ["canonical_af2_binder_aligned"], indirect=True)
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_two_role_inputs_keep_rate_numerator_denominator_and_gap(monkeypatch, role, campaign):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_STRUCTURAL_DIVERSITY_PROFILE", "tm_score_0_6")
    from trex import planner, supervisor
    evidence = replace(campaign[1], structural_diversity_profile="tm_score_0_6", recent_window_h=.5,
        run_su_count=8, run_su_count_delta=2, recent_allocated_worker_gpu_h=2.,
        su_per_gpu_h_recent=1., gpu_h_since_last_su=.7,
        foldseek_su_status="ok", foldseek_su_coverage=.75)
    payload = json.loads(planner.build_user_prompt(evidence, [], []) if role == "planner" else supervisor.build_user_prompt(evidence, [], []))
    view = payload["evidence"]
    assert view["new_su_clusters_last0.5h"] == 2
    assert view["allocated_worker_gpu_h_last0.5h"] == 2.
    assert view["new_su_per_gpu_h_last0.5h"] == 1.
    assert view["gpu_h_since_last_su"] == .7
    assert view["structural_tm_score"] == .6
    assert all(key not in json.dumps(view) for key in REMOVED)
    assert evidence.foldseek_su_coverage == .75
    # Exercise every existing packing tier, including the final core reductions.
    from trex.llm.context_packing import STEPS
    expected = {key: view[key] for key in ("new_su_clusters_last0.5h", "allocated_worker_gpu_h_last0.5h",
        "new_su_per_gpu_h_last0.5h", "gpu_h_since_last_su", "structural_tm_score")}
    for name, reduce in STEPS:
        reduce(payload)
        assert {key: payload["evidence"].get(key) for key in expected} == expected, name
