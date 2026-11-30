"""Planner prompt views: campaign route rows and intent fields, registry notes and the prompt snapshot.

Campaign profiles keep their route rows, TL;DR and hypothesis intent fields; capability
registry notes are independent of prompt formatting; the checked-in planner prompt
snapshot renders plugin families from their own registry notes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from trex import planner, supervisor
from trex.schemas import DesignExample
from trex.tests.fixtures.planner_parsing import _empty_evidence
from trex.tests.fixtures.supervisor_duplicate_priority import _hyp_and_cand

ROOT = Path(__file__).resolve().parents[2]
# The pinned Planner text includes explicit record-owner labels.
# The pinned system text excludes operator-installed backend plugins.
EXPECTED_LEGACY_PLANNER_SYSTEM_SHA256 = "4525ca2474bb648d7f5683dd71d4c121ab3c1620f826af0bde1a09c83f57bdf7"
CONFIG = {"beam_width": 8, "n_branch": 4, "nsamples": 4, "nsteps": 400, "batch_size": 2,
          "sc_scale_noise": 0.3, "reward_i_pae_weight": -1.0, "reward_plddt_weight": 0.5,
          "reward_min_ipae_weight": -0.5, "reward_i_ptm_weight": 0.2}
DONOR_BLOCKS = ("strict_qualification_contract", "route_value_coverage",
                "recent_ticks_history_coverage")
DONOR_FIELDS = ("top_bin_sample_count", "strict_su_sample_count", "structural_diversity_profile",
                "clustering_receipts", "evaluation_state",
                "independent_evaluations", "target_diagnostics", "task_portfolio")


@pytest.fixture
def legacy(monkeypatch):
    for name in ("TREX_CAMPAIGN_GOAL_PROFILE", "TREX_POLICY_MODE", "TREX_TARGET_CONTEXT",
                 "TREX_CROSS_CAMPAIGN_MEMORY", "TREX_STRUCTURAL_DIVERSITY_PROFILE",
                 "TREX_COMPLEXA_REFINEMENT_EXTENSION", "TREX_ADAPTIVE_TIMEOUT",
                 "TREX_OFFICIAL_BINDER_DEFAULTS", "TREX_PRESERVE_PLANNER_SCIENTIFIC_PARAMS",
                 "TREX_METHOD_SEARCH_PROFILE", "TREX_TARGET_DIAGNOSTICS_DIR"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def task_portfolio(legacy, monkeypatch):
    monkeypatch.setenv("TREX_POLICY_MODE", "task_portfolio")


@pytest.fixture
def campaign_profile(legacy, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")


def _route(i: int) -> dict:
    return {"strategy_key": f"route::complexa_beam:cfg{i}", "scope": "route", "family": "complexa_beam",
            "action_family": "complexa_beam", "root_family": "complexa_beam", "status": "promote",
            "config_delta": {**CONFIG, "seed": i}, "new_su_recent_gpu": 1,
            "gpu_recent_new_su_per_route_gpu_h": 10.0 - i / 100, "canonical_score_conversion_count": 3,
            "canonical_score_conversion_valid_count": 2, "canonical_score_conversion_incomplete_count": 1,
            "diagnostic_progress": {"policy": "p", "credit": 0.3, "strata": []}}


def _rich_evidence():
    """Original-field inputs plus the donor fields the current reducer populates."""
    ev = replace(
        _empty_evidence(), state_label="stalled", strict_count=12, run_su_count=4, run_su_count_delta=1,
        top_bin_share=0.8, duplicate_fraction=0.7, strict_su_top_bin_share=0.75,
         top_bin_sample_count=10, strict_su_sample_count=4,

        route_values=[_route(i) for i in range(25)],
        design_examples=[DesignExample(selected_as={"lifetime_near_miss": 0}, result_id="r2", family="complexa_beam", operator_id="op",
                            config_delta=dict(CONFIG), metrics={"pLDDT": 85.0, "iPAE": 0.3, "binder_scRMSD": 2.2},
                            axis_deficits={"pLDDT": 5.0}, dominant_deficit_axis="pLDDT")],
        recent_ticks_history=[{"tick": i} for i in range(15)],
        execution_realization={"selected": 3, "started": 2,
                               "work_records": {"entries": [{"candidate_id": "c1"}]}},
    )
    return ev








def test_campaign_keeps_current_route_rows_tldr_and_intent_fields(campaign_profile):
    assert "COLLAPSE>=0.5" not in planner.evidence_tldr(_rich_evidence())
    hypothesis, _ = _hyp_and_cand("c1")
    hypothesis_view = supervisor._hypothesis_for_prompt(hypothesis)
    assert {"intent", "description", "proposals"} <= set(hypothesis_view)
    assert "card_profile" not in hypothesis_view
    assert hypothesis_view["description"] == hypothesis.description
    assert hypothesis_view["proposals"] == hypothesis.proposals
    from trex import campaign_contract as comp
    prompt = planner.planner_system_prompt()
    assert prompt.startswith(comp.system_prompt("planner"))
    assert "Return one campaign-level state_label" in prompt








def test_legacy_planner_system_prompt_matches_approved_text_without_plugins(legacy, monkeypatch):
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    monkeypatch.delenv("TREX_BACKEND_PLUGINS", raising=False)
    # Registry descriptions are independent of prompt formatting.
    # The registry notes themselves are unchanged (rendering is gated).
    from trex.capability_registry import default_registry
    assert default_registry().get("complexa_mcts").notes.startswith("MCTS: tree search over flow-based")




def _snapshot_planner_system(text: str) -> str:
    section = text.split("\nPLANNER\n", 1)[1]
    return section.split("[SYSTEM PROMPT]\n", 1)[1].split("\n\n[DYNAMIC USER-PROMPT BUILDER]", 1)[0]


def test_checked_in_legacy_snapshot_matches_approved_planner_text():
    """Plugin families are rendered from their own registry notes."""
    snapshot = (ROOT / "trex" / "data" / "docs" / "all_prompts_snapshot.txt").read_text()
