"""Family comparison (L1/L2), first lease of a family without strict successes (L3) and the review view (L4)."""
from types import SimpleNamespace

import pytest

from trex.evidence.family_comparison import BEST_MIN_GPU_H, compare, poisson_interval
from trex.execution import first_lease
from trex.execution.campaign_runtime import review_comparison


def test_poisson_interval_matches_the_exact_garwood_bounds():
    lo, hi = poisson_interval(0)
    assert lo == 0 and hi == pytest.approx(2.9957, abs=1e-3)  # -ln(0.05)
    lo, hi = poisson_interval(4)
    assert lo == pytest.approx(1.3663, abs=1e-3) and hi == pytest.approx(9.1535, abs=1e-3)
    with pytest.raises(ValueError):
        poisson_interval(-1)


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
    out = compare({"rfd4_proteina": {"native_gpu_h": 7.21, "owned_su": 255},
                   "pxdesign": {"native_gpu_h": 1.62, "owned_su": 3}})
    assert out["families"]["pxdesign"]["evidence"] == "below_best" and out["families"]["rfd4_proteina"]["evidence"] == "measured"


def test_the_best_family_needs_the_minimum_recorded_gpu_h_and_missing_counts_are_unknown():
    out = compare({"proteinmpnn_redesign": {"native_gpu_h": 0.02, "owned_su": 1},
                   "rfd4_proteina": {"native_gpu_h": 1.0, "owned_su": 0},
                   "bindcraft2": {"native_gpu_h": 1.0, "owned_su": None}})
    assert out["best_family"] is None and out["best_min_gpu_h"] == BEST_MIN_GPU_H
    assert out["families"]["proteinmpnn_redesign"]["evidence"] == "measured"
    assert out["families"]["rfd4_proteina"]["evidence"] == "not_ruled_out"  # nothing to compare with
    assert out["families"]["bindcraft2"]["evidence"] == "unknown"


def _state(**batches):
    return {"batches": batches}


def test_first_lease_of_a_family_without_strict_is_clamped():
    batch = {"method_family": "bindcraft2", "cap_gpu_h": 1.5, "next_review_after_s": 3600}
    record = first_lease.clamp(batch, _state(), proven=set())
    assert (batch["cap_gpu_h"], batch["next_review_after_s"]) == (0.5, 900.0)
    assert record == batch["first_lease_clamp"] == {
        "rule": "first_lease_family_without_strict", "family": "bindcraft2", "requested_gpu_h": 1.5, "cap_gpu_h": 0.5,
        "first_lease_cap_gpu_h": 0.5, "requested_review_s": 3600, "next_review_after_s": 900.0}


def test_the_cap_is_never_below_what_the_family_needed_for_finals():
    state = _state(a={"method_family": "bindcraft2", "batch_sealed": True, "final_rows": [{}], "charged_gpu_h": 0.7},
                   b={"method_family": "bindcraft2", "batch_sealed": True, "final_rows": [], "charged_gpu_h": 0.2},
                   c={"method_family": "bindcraft2", "batch_sealed": True, "final_rows": [{}], "charged_gpu_h": 1.1})
    assert first_lease.first_lease_cap(state, "bindcraft2") == 0.7
    assert first_lease.first_lease_cap(state, "rfd4_proteina") == first_lease.FIRST_LEASE_GPU_H


@pytest.mark.parametrize("batch,proven", [
    ({"method_family": "rfd4_proteina", "cap_gpu_h": 1.5, "next_review_after_s": 3600}, {"rfd4_proteina"}),
    ({"method_family": "proton_pottsmpnn_redesign", "native_resource": "cpu", "cap_gpu_h": 1.5, "next_review_after_s": 3600}, set()),
    ({"method_family": "bindcraft2", "su_repeat_origin": {"kind": "idle_fill"}, "cap_gpu_h": 1.5, "next_review_after_s": 3600}, set()),
    ({"method_family": "bindcraft2", "cap_gpu_h": 0.3, "next_review_after_s": 600}, set()),
])
def test_proven_cpu_copied_or_already_short_leases_are_unchanged(batch, proven):
    before = dict(batch)
    assert first_lease.clamp(batch, _state(), proven) is None and batch == before


def _records(*rows):
    return [SimpleNamespace(bins={"canonical_evaluation_class": cls, "generation_launch_id": gid}) for gid, cls in rows]


def test_strict_families_follow_the_generating_launch():
    archive = SimpleNamespace(iter_records=lambda cls, copy_records=False: _records(("g1", "strict"), ("g2", "near_miss")))
    state = _state(g1={"method_family": "rfd4_proteina"}, g2={"method_family": "bindcraft2"})
    assert first_lease.strict_families(SimpleNamespace(archive=archive), state) == {"rfd4_proteina"}


def test_the_review_view_shows_recorded_progress_without_projections():
    accounting = {"bindcraft2": {"native_gpu_h": 7.6086, "canonical_evaluation_gpu_h": 0.0427},
                  "rfd4_proteina": {"native_gpu_h": 0.0151, "canonical_evaluation_gpu_h": 0.0443}}
    ledger = {"columns": ["family", "owned_su", "strict_rows", "near_miss_rows"],
              "routes": {"r1": ["bindcraft2", 4, 17, 13], "r2": ["rfd4_proteina", 0, 0, 0]}, "total": 2, "shown": 2}
    evidence = SimpleNamespace(family_route_accounting=accounting, route_ledger=ledger)
    archive = SimpleNamespace(iter_records=lambda cls, copy_records=False: _records(("b1", "strict"), ("b2", "strict"), ("b2", "strict")))
    view = {"items": {"b1": {"method": "rfd4_proteina", "state": "claimed", "cap_gpu_h": 0.5, "elapsed_worker_gpu_h": 0.1},
                      "b2": {"method": "bindcraft2", "state": "claimed", "cap_gpu_h": 1.5, "elapsed_worker_gpu_h": 0.5},
                      "q": {"method": "bindcraft2", "state": "reserved", "cap_gpu_h": 1.5}}}
    review_comparison(SimpleNamespace(archive=archive), evidence, _state(), view,
                      {"bindcraft2": {"executable": True}, "rfd4_proteina": {"executable": True}})
    b1, b2 = view["items"]["b1"], view["items"]["b2"]
    assert b1["strict_so_far"] == 1 and b1["family_evidence"]["evidence"] == "not_ruled_out"
    assert b2["strict_so_far"] == 2 and b2["family_evidence"]["su"] == 4
    assert b2["family_evidence"]["su_per_gpu_h_90"] == pytest.approx([0.179, 1.196], abs=1e-3)
    assert not {"opportunity", "su_at_best_lower_bound"} & (b1.keys() | b2.keys())  # no projected SU
    assert "strict_so_far" not in view["items"]["q"] and "comparison_meaning" in view
