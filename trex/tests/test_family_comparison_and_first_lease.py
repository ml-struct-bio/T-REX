"""Family comparison (L1/L2), first lease of a family without strict successes (L3) and the review view (L4)."""
from types import SimpleNamespace

import pytest

from trex.evidence.family_comparison import PROBE_FLOOR_GPU_H, compare, poisson_interval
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
    # CD45 I1+I3 seed 0 at the end of the run, plus two made-up families.
    return {"bindcraft2": {"native_gpu_h": 7.6086, "canonical_evaluation_gpu_h": 0.0427, "owned_su": 4},
            "rfd4_proteina": {"native_gpu_h": 0.0151, "canonical_evaluation_gpu_h": 0.0443, "owned_su": 0},
            "complexa_mcts": {"native_gpu_h": 2.0, "canonical_evaluation_gpu_h": 0.0, "owned_su": 0},
            "pxdesign": {"native_gpu_h": 40.0, "canonical_evaluation_gpu_h": 0.0, "owned_su": 0}}


def test_a_zero_from_a_tiny_sample_is_unexplored_not_worse():
    out = compare(_accounting(), ["bindcraft2", "rfd4_proteina", "complexa_mcts", "pxdesign", "esmfold2_design"])
    rows = out["families"]
    assert out["best_family"] == "bindcraft2" and out["best_su_per_gpu_h_lower"] == pytest.approx(0.179, abs=1e-3)
    assert rows["bindcraft2"]["evidence"] == "measured"
    assert rows["bindcraft2"]["su_per_gpu_h_90"] == pytest.approx([0.179, 1.196], abs=1e-3)
    assert rows["rfd4_proteina"]["evidence"] == "unexplored" and rows["rfd4_proteina"]["route_gpu_h"] < PROBE_FLOOR_GPU_H
    assert rows["rfd4_proteina"]["su_per_gpu_h_90"][1] > 40  # 0 SU over 0.06 GPU-h still allows ~50 SU per GPU-h
    assert rows["complexa_mcts"]["evidence"] == "inconclusive"  # 0 SU over 2 GPU-h: upper bound 1.5 > 0.179
    assert rows["pxdesign"]["evidence"] == "below_best"  # 0 SU over 40 GPU-h: upper bound 0.075 < 0.179
    assert rows["esmfold2_design"] == {"route_gpu_h": 0.0, "su": None, "evidence": "unexplored"}


def test_without_a_measured_family_nothing_is_below_best():
    out = compare({"rfd4_proteina": {"native_gpu_h": 1.0, "owned_su": 0}}, [])
    assert out["best_family"] is None and out["families"]["rfd4_proteina"]["evidence"] == "inconclusive"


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
    assert b1["strict_so_far"] == 1 and b1["family_evidence"]["evidence"] == "unexplored"
    assert b2["strict_so_far"] == 2 and b2["family_evidence"]["su"] == 4
    assert b2["family_evidence"]["su_per_gpu_h_90"] == pytest.approx([0.179, 1.196], abs=1e-3)
    assert not {"opportunity", "su_at_best_lower_bound"} & (b1.keys() | b2.keys())  # no projected SU
    assert "strict_so_far" not in view["items"]["q"] and "comparison_meaning" in view
