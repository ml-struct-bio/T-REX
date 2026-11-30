"""Canonical credit needs canonical provenance; native, incomplete and unknown-coverage facts get none."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import pytest

from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
from trex.dedup_trust import near_miss_dedup_trusted, near_miss_dedup_trusted_from_evidence
from trex.evaluation_policy import record_binding, resolve
from trex.evidence.attribution import is_canonical_su_record
from trex.schemas import ResultRecord, to_jsonable


def canonical():
    policy = resolve(STRUCTURAL_BINDER_PROFILE)
    return ResultRecord("R-current", ["C-current"], "target", "structure_refilter",
         {"pLDDT": 94., "iPAE": .1, "binder_scRMSD": .8},
          .5, "ok",
        bins={**record_binding(policy), "observation_profile": STRUCTURAL_BINDER_PROFILE,
            "evaluation_status": "complete", "canonical_evaluation_class": "strict",
            "canonical_primary": "true", "refilter_role": "canonical_score_conversion"})


def test_current_complete_primary_canonical_measurement_keeps_su_eligibility(monkeypatch):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    row = canonical()
    before = deepcopy(to_jsonable(row))
    assert is_canonical_su_record(row)
    assert to_jsonable(row) == before


@pytest.mark.parametrize("key", ["observation_profile", "evaluation_status",
    "canonical_evaluation_class", "canonical_primary"])
def test_strict_numbers_do_not_reconstruct_missing_canonical_provenance(monkeypatch, key):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    row = canonical()
    bins = {k: v for k, v in row.bins.items() if k != key}
    missing = replace(row, bins=bins)
    assert not is_canonical_su_record(missing)
    assert missing.metrics == row.metrics and missing.gpu_h == row.gpu_h


@pytest.mark.parametrize("changes", [{"method_family": "complexa_beam"},
    {"method_family": "esmfold2_full"}, {"exit_status": "incomplete"}])
def test_native_and_incomplete_facts_never_get_canonical_credit(monkeypatch, changes):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    assert not is_canonical_su_record(replace(canonical(), **changes))


@pytest.mark.parametrize("status,coverage,expected", [
    ("ok", 1., True), ("cached_ok", 1., True), ("ok", .5, False),
    ("ok", None, True), ("cached_ok", None, True),
    (None, None, True), ("unknown", None, False),
    ("legacy_or_unknown", None, True), ("failed", 1., False),
    ("no_binary", None, False), ("disabled", 1., False)])
def test_positive_rescue_counts_require_measured_dedup_coverage(status, coverage, expected):
    assert near_miss_dedup_trusted(status, coverage, near_miss_count=3) is expected
    evidence = SimpleNamespace(near_miss_count=3, near_miss_dedup_status=status,
                               near_miss_dedup_coverage=coverage)
    before = vars(evidence).copy()
    assert near_miss_dedup_trusted_from_evidence(evidence) is expected
    assert vars(evidence) == before


def test_zero_rescue_count_adds_no_evidence_or_execution_restriction():
    assert near_miss_dedup_trusted(None, None, near_miss_count=0)
    assert near_miss_dedup_trusted_from_evidence(SimpleNamespace(near_miss_count=0))


# Deliberately the native_af2 library branch of is_canonical_su_record, which no campaign selects.
@pytest.mark.native_library
@pytest.mark.parametrize("family,role,expected", [
    ("complexa_beam", None, True),
    ("structure_refilter", "canonical_score_conversion", True),
    ("structure_refilter", "parent_model_refold", False),
])
def test_current_native_af2_profile_retains_original_su_policy(monkeypatch, family, role, expected):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "native_af2")
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_legacy_refold")
    bins = {"strict_score_source": "complexa_af2folding_canonical"}
    if role is not None:
        bins["refilter_role"] = role
    row = replace(canonical(), method_family=family, bins=bins)
    before = deepcopy(to_jsonable(row))
    assert is_canonical_su_record(row) is expected
    assert to_jsonable(row) == before


# Deliberately the native_af2 library branch of is_canonical_su_record, which no campaign selects.
@pytest.mark.native_library
def test_native_campaign_still_enforces_an_explicit_canonical_row_profile(monkeypatch):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "native_af2")
    row = canonical()
    assert is_canonical_su_record(row)
    assert not is_canonical_su_record(replace(row,
        bins={k:v for k,v in row.bins.items() if k != "canonical_primary"}))
