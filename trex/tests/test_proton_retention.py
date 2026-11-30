from copy import deepcopy

import pytest

from trex.identity import digest
from trex.proton.retention import structural_retention, matched_contrast, within_group_pareto


from trex.tests.fixtures.proton_retention import metrics, entry  # noqa: F401


def test_same_nonstrict_class_does_not_hide_deterioration():
    out = structural_retention(metrics(pLDDT=89), metrics(pLDDT=80),
                               tau={"pLDDT": 2, "ipTM": 0, "scRMSD": 0})
    assert all(out["absolute_floor"].values())
    assert out["status"] == "relative_deterioration"
    assert out["parent_relative_delta"]["pLDDT"] == -9
    assert not out["expansion_authorized"]


def test_tau_unfrozen_cannot_be_replaced_by_same_class_or_zero_noise():
    out = structural_retention(metrics(), metrics())
    assert out["status"] == "tau_unfrozen" and out["relative_retention"] is None
    assert not out["calibration_receipt_verified"]


@pytest.mark.parametrize("child,passed", [(metrics(pLDDT=80,ipTM=.7,scRMSD=3.499), True),
                                         (metrics(scRMSD=3.5), False),
                                         (metrics(pLDDT=79.999), False), (metrics(ipTM=.6999), False)])
def test_absolute_floor_has_exact_plan_boundaries(child, passed):
    out = structural_retention(metrics(), child)
    assert all(out["absolute_floor"].values()) is passed
    assert (out["status"] == "tau_unfrozen") is passed


def test_missing_axis_is_incomplete_not_a_zero_or_failure():
    child = metrics(ipTM=None)
    out = structural_retention(metrics(), child)
    assert out["status"] == "incomplete" and out["parent_relative_delta"] is None


@pytest.mark.parametrize("bad", [float('nan'), float('inf'), True, "80"])
def test_nonfinite_or_wrong_metric_types_are_rejected(bad):
    with pytest.raises(ValueError):
        structural_retention(metrics(), metrics(pLDDT=bad))


@pytest.mark.parametrize("tau", [{}, {"pLDDT": -1, "ipTM": 0, "scRMSD": 0},
                                 {"pLDDT": 0, "ipTM": True, "scRMSD": 0}])
def test_tolerance_must_be_explicit_finite_and_axis_specific(tau):
    with pytest.raises(ValueError):
        structural_retention(metrics(), metrics(), tau=tau)


def test_numerical_pass_does_not_grant_expansion_or_calibration():
    out = structural_retention(metrics(), metrics(), tau={"pLDDT": 0, "ipTM": 0, "scRMSD": 0})
    assert out["status"] == "numerical_pass"
    assert not out["expansion_authorized"] and not out["calibration_receipt_verified"]


def test_matched_lambda0_records_actual_energy_and_L_deltas():
    arm, base = entry(1, (3., -2., 2)), entry(0, (1., 0., 1))
    base["lambda"] = 0
    arm["canonical_evaluation_metrics"]["pLDDT"] = 82
    out = matched_contrast(arm, base)
    assert out["status"] == "complete_comparison"
    assert out["energy_delta"] == {"H_stab": 2, "selective_energy": -2}
    assert out["canonical_evaluation_delta"]["pLDDT"] == -3
    assert out["same_canonical_molecule"] is False


@pytest.mark.parametrize("change", [{"comparison_group_id": digest("other")}, {"solver_seed": 1}, {"lambda": .4}])
def test_wrong_group_or_solver_seed_or_nonzero_control_is_rejected(change):
    base = {**entry(0), "lambda": 0, **change}
    with pytest.raises(ValueError, match="matched group"):
        matched_contrast(entry(1), base)


def test_missing_lambda0_L_never_becomes_a_complete_comparison():
    base = {**entry(0), "lambda": 0, "canonical_evaluation_metrics": None}
    assert matched_contrast(entry(1), base)["status"] == "incomplete"


def test_pareto_preserves_tradeoffs_ties_and_one_protein_for_duplicate_tokens():
    rows = [entry(0,(0,2,1)), entry(1,(2,0,1)), entry(2,(3,3,2)),
            entry(3,(0,2,1),molecule='0')]
    before = deepcopy(rows)
    out = within_group_pareto(digest("group"), rows)
    assert set(out["nondominated_hypotheses"]) == {digest(i) for i in (0,1,3)}
    assert out["distinct_molecules"] == 3
    assert len(next(r for r in out["molecules"] if r["molecule_key"] == digest('0'))["hypotheses"]) == 2
    assert rows == before and not out["expansion_authorized"]


def test_raw_potts_cannot_be_ranked_across_groups():
    with pytest.raises(ValueError, match="Cross-group"):
        within_group_pareto(digest("different"), [entry(1)])
    with pytest.raises(ValueError, match="Duplicate"):
        within_group_pareto(digest("group"), [entry(1), entry(1)])


def test_incomplete_paired_archive_exposes_pending_not_fabricated_comparisons(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from trex.execution import proton_evidence
    group = digest("group")
    batch = {"admission_mode": "paired_block", "paired_group_id": group,
             "candidate_id": "batch", "final_rows": []}
    parent = {"local_ref": {}, "admission": {"raw_L": metrics()}, "full_ecd_geometry": {"status": "review_required"}}
    monkeypatch.setattr(proton_evidence, "load_plan", lambda *_, **__: (
        {"plan_path": "plan", "plan_sha256": digest("plan"), "family": "H", "parent_id": digest("p"),
         "comparison_group_id": group}, parent))
    monkeypatch.setattr(proton_evidence, "checked_json", lambda *_: {
        "chosen_site": 0, "designable_binder_positions": [1], "normalization": {"sdH": 2., "sdSel": 1e-6}})
    adapter = SimpleNamespace(ledger=SimpleNamespace(read=lambda: {"batches": {"batch": batch}},
        _batch_summary=lambda *_: {"paired_canonical_evaluation_complete": False}), config={"proton": {}},
        archive=SimpleNamespace(iter_records=lambda *_: [], root=tmp_path), target_profile={"t": 1},
        evaluator={"e": 1})  # tau status is bound to the evaluator/target digests
    result = proton_evidence.paired_evidence(adapter)[0]
    assert len(result["arms"]) == 8 and not result["expansion_enabled"]
    assert result["retention_and_Pareto_status"] == "tau_unfrozen"
    assert result["pareto_diagnostic"]["status"] == "incomplete_native_group"
    assert all(a["retention_diagnostic"]["status"] == "incomplete" for a in result["arms"])
    assert all(a["matched_lambda0_contrast"]["energy_delta"] is None for a in result["arms"])
    assert all(not a["expansion_eligibility"]["eligible"] for a in result["arms"])
    # A plan without diagnostics: a floored selective spread is never informative.
    assert result["normalization"]["spread_flags"]["selective_axis"] == "uninformative_floored"
