"""Family comparison (L1/L2) and the review view (L4)."""
from types import SimpleNamespace

import pytest

from trex.evidence.family_comparison import BEST_MIN_GPU_H, compare, poisson_interval
from trex.execution.campaign_runtime import review_comparison


def test_poisson_interval_matches_the_exact_garwood_bounds():
    lo, hi = poisson_interval(0)
    assert lo == 0 and hi == pytest.approx(2.9957, abs=1e-3)  # -ln(0.05)
    lo, hi = poisson_interval(4)
    assert lo == pytest.approx(1.3663, abs=1e-3) and hi == pytest.approx(9.1535, abs=1e-3)
    with pytest.raises(ValueError):
        poisson_interval(-1)


def test_poisson_interval_of_a_large_count_is_not_capped_by_underflow():
    # exp(-mean) underflows above a mean of ~745; the exact Garwood bounds of 1000 events are 948.56 and 1053.60.
    lo, hi = poisson_interval(1000)
    assert lo == pytest.approx(948.560, abs=0.01) and hi == pytest.approx(1053.603, abs=0.01)


def test_a_family_with_one_unknown_cost_component_has_unknown_gpu_h():
    out = compare({"bindcraft2": {"native_gpu_h": None, "canonical_evaluation_gpu_h": 0.25, "owned_su": 5}})
    assert out["families"]["bindcraft2"]["route_gpu_h"] is None and out["families"]["bindcraft2"]["evidence"] == "unknown"


def test_the_evidence_view_lists_enabled_families_never_launched(monkeypatch):
    from trex.decision_context import evidence_view
    from trex.tests.fixtures import prompt_growth as growth
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    context = growth.build_context(n_rows=120, n_decisions=10, n_failing=2, n_open=2, n_cards=8, n_groups=2, n_plans=4)
    enabled = {f for f, cap in context["capabilities"].items() if cap.get("executable")}
    assert enabled and enabled <= set(evidence_view(growth.evidence(context))["family_comparison"]["families"])


def _accounting():
    # Route GPU-h, evaluated designs, strict rows and SU of CD45 L1-L4 seed 0 at the end of the run
    # (native/evaluation split made up), plus a made-up long family without SU.
    return {"complexa_mcts": {"native_gpu_h": 9.0, "canonical_evaluation_gpu_h": 0.2879, "canonical_L_evaluated": 203,
                              "strict_rows": 29, "owned_su": 25},
            "rfd4_proteina": {"native_gpu_h": 0.0337, "canonical_evaluation_gpu_h": 0.077, "canonical_L_evaluated": 16,
                              "strict_rows": 0, "owned_su": 0},
            "pxdesign": {"native_gpu_h": 40.0, "canonical_evaluation_gpu_h": 0.0, "canonical_L_evaluated": 400,
                         "strict_rows": 0, "owned_su": 0}}


def test_a_zero_from_few_designs_is_not_ruled_out_and_a_long_zero_is_below_best():
    out = compare(_accounting(), ["complexa_mcts", "rfd4_proteina", "pxdesign", "esmfold2_design"])
    rows = out["families"]
    assert out["best_family"] == "complexa_mcts" and out["best_su_per_gpu_h_lower"] == pytest.approx(1.871, abs=1e-3)
    assert rows["complexa_mcts"]["evidence"] == "measured"
    assert rows["rfd4_proteina"] == {"route_gpu_h": 0.1107, "evaluated": 16, "strict": 0, "su": 0, "su_per_gpu_h": 0.0,
                                     "su_per_gpu_h_90": [0.0, pytest.approx(27.06, abs=0.01)], "evidence": "not_ruled_out"}
    assert rows["pxdesign"]["evidence"] == "below_best"  # 0 SU over 40 GPU-h: upper bound 0.075 < 1.871
    assert rows["esmfold2_design"] == {"route_gpu_h": 0.0, "evaluated": 0, "strict": 0, "su": 0, "evidence": "not_ruled_out"}
    assert {row["evidence"] for row in rows.values()} <= {"measured", "not_ruled_out", "below_best", "unknown"}


def test_a_family_with_su_can_be_below_best():
    # CbAgo L1-L4 seed 0: PXDesign 3 SU over 1.62 GPU-h next to RFD4 255 SU over 7.21 GPU-h.
    out = compare({"rfd4_proteina": {"native_gpu_h": 7.21, "canonical_evaluation_gpu_h": 0, "owned_su": 255},
                   "pxdesign": {"native_gpu_h": 1.62, "canonical_evaluation_gpu_h": 0, "owned_su": 3}})
    assert out["families"]["pxdesign"]["evidence"] == "below_best" and out["families"]["rfd4_proteina"]["evidence"] == "measured"


def test_the_best_family_needs_the_minimum_recorded_gpu_h_and_missing_counts_are_unknown():
    out = compare({"proteinmpnn_redesign": {"native_gpu_h": 0.02, "canonical_evaluation_gpu_h": 0, "owned_su": 1},
                   "rfd4_proteina": {"native_gpu_h": 1.0, "canonical_evaluation_gpu_h": 0, "owned_su": 0},
                   "bindcraft2": {"native_gpu_h": 1.0, "canonical_evaluation_gpu_h": 0, "owned_su": None}})
    assert out["best_family"] is None and out["best_min_gpu_h"] == BEST_MIN_GPU_H
    assert out["families"]["proteinmpnn_redesign"]["evidence"] == "measured"
    assert out["families"]["rfd4_proteina"]["evidence"] == "not_ruled_out"  # nothing to compare with
    assert out["families"]["bindcraft2"]["evidence"] == "unknown"


def _state(**batches):
    return {"batches": batches}


def test_the_review_view_shows_recorded_progress_without_projections():
    accounting = {"bindcraft2": {"native_gpu_h": 7.6086, "canonical_evaluation_gpu_h": 0.0427},
                  "rfd4_proteina": {"native_gpu_h": 0.0151, "canonical_evaluation_gpu_h": 0.0443}}
    ledger = {"columns": ["family", "owned_su", "strict_rows", "near_miss_rows"],
              "routes": {"r1": ["bindcraft2", 4, 17, 13], "r2": ["rfd4_proteina", 0, 0, 0]}, "total": 2, "shown": 2}
    evidence = SimpleNamespace(family_route_accounting=accounting, route_ledger=ledger)
    view = {"items": {"b1": {"method": "rfd4_proteina", "state": "claimed", "cap_gpu_h": 0.5, "elapsed_worker_gpu_h": 0.1},
                      "b2": {"method": "bindcraft2", "state": "claimed", "cap_gpu_h": 1.5, "elapsed_worker_gpu_h": 0.5},
                      "q": {"method": "bindcraft2", "state": "reserved", "cap_gpu_h": 1.5}}}
    review_comparison(evidence, _state(), view,
                      {"bindcraft2": {"executable": True}, "rfd4_proteina": {"executable": True}},
                      {"b1": {"strict": 1}, "b2": {"strict": 2}})
    b1, b2 = view["items"]["b1"], view["items"]["b2"]
    assert b1["strict_so_far"] == 1 and b1["family_evidence"]["evidence"] == "not_ruled_out"
    assert b2["strict_so_far"] == 2 and b2["family_evidence"]["su"] == 4
    assert b2["family_evidence"]["su_per_gpu_h_90"] == pytest.approx([0.179, 1.196], abs=1e-3)
    assert not {"opportunity", "su_at_best_lower_bound"} & (b1.keys() | b2.keys())  # no projected SU
    assert "strict_so_far" not in view["items"]["q"] and "comparison_meaning" in view


def test_an_unavailable_route_ledger_is_shown_as_unknown_not_as_zero():
    # What project_evidence records when the route ledger build raises: no accounting, no launch outcomes.
    evidence = SimpleNamespace(route_ledger={"status": "unavailable", "reason": "KeyError: 'x'"}, family_route_accounting={})
    view = {"items": {"b1": {"method": "bindcraft2", "state": "claimed", "cap_gpu_h": 1.5, "elapsed_worker_gpu_h": 0.9}}}
    review_comparison(evidence, _state(), view, {"bindcraft2": {"executable": True}}, None)
    assert view["items"]["b1"]["strict_so_far"] is None
    assert view["items"]["b1"]["family_evidence"] == {"evidence": "unknown", "route_gpu_h": None, "evaluated": None,
                                                      "strict": None, "su": None}


def test_family_comparison_survives_the_core_evidence_step():
    """The packed core keeps the per-family comparison exactly (a KEEP member beside family_route_accounting)."""
    import copy
    from trex.llm.context_packing import _core_evidence
    comparison = compare(_accounting(), ["complexa_mcts", "rfd4_proteina", "pxdesign", "esmfold2_design"])
    out = {"evidence": {"family_comparison": copy.deepcopy(comparison), "family_route_accounting": {"x": 1},
                        "route_values": [{"dropped": True}], "presentation": {"full_summary_ref": None}}}
    _core_evidence(out)
    assert out["evidence"]["packed_core"] is True and "route_values" not in out["evidence"]
    assert out["evidence"]["family_comparison"] == comparison
