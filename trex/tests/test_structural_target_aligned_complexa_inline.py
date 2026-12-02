"""Complexa designs judged by Complexa's own AF2 check under ``canonical_af2_structural_target_aligned``.

The parser takes the strict axes from the Complexa row, the launch pins the canonical
gate's AF2 settings, the controller verifies the structure before the archive append,
and SU eligibility accepts a strict inline row without a canonical L.
"""
import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_TARGET_PROFILE as NEW
from trex.output_parsers.types import ParserContext
from trex.tests.fixtures.structural_target_aligned import STRICT, complexa_record, controller

ROW = {"sample_type": "final", "af2folding_plddt_log": "0.93", "af2folding_i_pae": "0.1", "af2folding_rmsd": "1.0",
       "af2folding_i_ptm_log": "0.85"}


def _parse(tmp_path, monkeypatch, profile, row=ROW):
    from trex.output_parsers.complexa import parse_complexa_output
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", profile)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    out = tmp_path / profile
    out.mkdir(parents=True)
    pdb = out / "s0.pdb"
    pdb.write_text("ATOM\n")
    with (out / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pdb_path", *row])
        writer.writeheader()
        writer.writerow({"pdb_path": str(pdb), **row})
    ctx = ParserContext(target_id="T", runtime_bucket_id="rb", candidate_id="cand", parent_ids=["cand"],
                        method_family="complexa_beam", tick_id="t1")
    (record,) = parse_complexa_output(out, ctx)
    return record


def test_parser_takes_the_canonical_axes_from_the_complexa_row(tmp_path, monkeypatch):
    record = _parse(tmp_path, monkeypatch, NEW)
    assert record.metrics["pLDDT"] == pytest.approx(93.) and record.metrics["iPAE"] == .1
    assert record.metrics["binder_scRMSD"] == 1. and record.metrics["ipTM"] == .85
    assert record.metrics["complexa_native_binder_scRMSD"] == 1.
    assert record.bins["strict_score_source"] == "complexa_af2folding_canonical"
    assert "needs_canonical_score_conversion" not in record.bins
    binder = _parse(tmp_path, monkeypatch, STRUCTURAL_BINDER_PROFILE)
    assert "pLDDT" not in binder.metrics and "strict_score_source" not in binder.bins
    assert binder.bins["complexa_af2folding_status"] == "native_not_canonical_under_observation_profile"
    missing = _parse(tmp_path / "m", monkeypatch, NEW, {**ROW, "af2folding_rmsd": ""})
    assert "pLDDT" not in missing.metrics and missing.bins["complexa_af2folding_status"] == "missing_core_metrics"


def _slot(config_delta):
    return SimpleNamespace(proc=None, cand=SimpleNamespace(candidate_id="cand", config_delta=config_delta),
                           launched_at=0.)


def test_launch_pinned_settings_keep_the_inline_axes(tmp_path, monkeypatch):
    from trex.af2_protocol import annotate_native_result, complexa_inline_settings, protocol_hash
    record = _parse(tmp_path, monkeypatch, NEW)
    pinned = annotate_native_result(_slot({}), record)
    assert pinned.metrics["pLDDT"] == record.metrics["pLDDT"]
    assert pinned.bins["scoring_protocol_status"] == "complexa_inline_launch_pinned"
    settings = complexa_inline_settings({"reward_af2_model_nums": "0"})
    assert pinned.bins["scoring_protocol_id"] == "complexa_af2folding_inline"
    assert pinned.bins["scoring_protocol_sha256"] == protocol_hash(settings)
    assert "++generation.reward_model.reward_models.af2folding.model_nums=0" in settings["overrides"]


def test_another_af2_model_pool_is_not_an_inline_measurement(tmp_path, monkeypatch):
    from trex.af2_protocol import annotate_native_result
    record = _parse(tmp_path, monkeypatch, NEW)
    pooled = annotate_native_result(_slot({"reward_af2_model_nums": "0,1,2,3,4"}), record)
    assert not {"pLDDT", "iPAE", "binder_scRMSD", "ipTM"} & set(pooled.metrics)
    assert pooled.metrics["complexa_native_pLDDT"] == pytest.approx(93.)
    assert "strict_score_source" not in pooled.bins
    assert pooled.bins["complexa_af2folding_status"] == "native_not_canonical_launch_settings"
    assert pooled.bins["needs_canonical_score_conversion"] == "1"


def test_binder_aligned_native_rows_are_unchanged(tmp_path, monkeypatch):
    from trex.af2_protocol import annotate_native_result
    record = _parse(tmp_path, monkeypatch, STRUCTURAL_BINDER_PROFILE)
    annotated = annotate_native_result(_slot({}), record)
    assert annotated.bins["scoring_protocol_status"] == "missing_or_mismatched"
    assert "pLDDT" not in annotated.metrics


@pytest.fixture
def inline(tmp_path, monkeypatch):
    return controller(tmp_path, monkeypatch, family="complexa_beam", candidate_id="cx")


def test_annotate_verifies_the_structure_and_labels_the_strict_class(inline):
    from trex.evaluation_policy import record_policy, resolve
    from trex.evidence.attribution import is_canonical_su_record, is_complexa_inline_record
    built, candidate, pdb, _ = inline
    row = built.annotate_result(complexa_record(candidate, "r1", pdb), candidate, None)
    bins = row.bins
    assert bins["inline_evaluation_status"] == "complete" and bins["evaluation_status"] == "complete"
    assert bins["canonical_evaluation_class"] == "strict" and bins["canonical_primary"] == "true"
    assert bins["observation_profile"] == NEW and bins["evaluation_source"] == "complexa_inline"
    assert bins["binder_chain"] == "B" and bins["target_chains"] == "A"
    assert bins["output_chain_identity"] == "verified"
    assert json.loads(row.artifacts["output_chain_map"])["binder_chain"] == "B"
    assert bins["molecule_key"] == built._row(complexa_record(candidate, "r1", pdb), 0)["molecule_key"]
    assert record_policy(row) == resolve(NEW).values
    assert is_complexa_inline_record(row) and is_canonical_su_record(row)
    # Eligibility does not require the canonical primary claim; Foldseek deduplicates SU.
    assert is_canonical_su_record(replace(row, bins={**bins, "canonical_primary": "false"}))


def test_valid_nonstrict_and_near_miss_inline_rows(inline):
    from trex.evaluation_policy import record_policy
    from trex.evidence.attribution import is_canonical_su_record, is_near_miss_credit
    from trex.success_criteria import is_near_miss
    built, candidate, pdb, _ = inline
    metrics = {"pLDDT": 92., "iPAE": .35, "binder_scRMSD": 1.}
    row = built.annotate_result(complexa_record(candidate, "r2", pdb, metrics=metrics), candidate, None)
    assert row.bins["canonical_evaluation_class"] == "valid_nonstrict"
    assert not is_canonical_su_record(row)
    assert is_near_miss(row.metrics, policy=record_policy(row)) and is_near_miss_credit(row)


def test_failed_admission_checks_demote_to_native_metrics(inline):
    from trex.evidence.attribution import is_canonical_su_record
    built, candidate, pdb, _ = inline
    record = complexa_record(candidate, "r3", pdb, bins={"binder_sequence": "AAAA"})
    row = built.annotate_result(record, candidate, None)
    assert row.bins["inline_evaluation_status"] == "failed"
    assert "Native sequence differs" in row.bins["inline_evaluation_error"]
    assert "strict_score_source" not in row.bins and row.bins["canonical_evaluation_class"] == "unavailable"
    assert not {"pLDDT", "iPAE", "binder_scRMSD", "ipTM"} & set(row.metrics)
    assert row.metrics["complexa_native_pLDDT"] == pytest.approx(93.)
    assert not is_canonical_su_record(row)


def test_invalid_inline_metrics_are_demoted(inline):
    built, candidate, pdb, _ = inline
    row = built.annotate_result(complexa_record(candidate, "r4", pdb, metrics={"pLDDT": 93., "iPAE": .1}),
                                candidate, None)
    assert row.bins["inline_evaluation_status"] == "failed" and "invalid" in row.bins["inline_evaluation_error"]


def test_rows_without_a_launch_pinned_inline_measurement_are_untouched(inline):
    built, candidate, pdb, _ = inline
    record = complexa_record(candidate, "r5", pdb, bins={"scoring_protocol_status": "missing_or_mismatched"})
    row = built.annotate_result(record, candidate, None)
    assert "inline_evaluation_status" not in row.bins and "evaluation_status" not in row.bins


def test_binder_aligned_controller_never_annotates_inline(tmp_path, monkeypatch):
    built, candidate, pdb, _ = controller(tmp_path, monkeypatch, STRUCTURAL_BINDER_PROFILE, family="complexa_beam",
                                          candidate_id="cx")
    row = built.annotate_result(complexa_record(candidate, "r6", pdb), candidate, None)
    assert "inline_evaluation_status" not in row.bins


def test_canonical_L_over_an_inline_judged_source_is_rejected(tmp_path, monkeypatch):
    """A design already judged by Complexa's own AF2 check never also mints a canonical L."""
    from trex.schemas import ResultRecord
    built, candidate, pdb, _ = controller(tmp_path, monkeypatch)
    source = ResultRecord("src", [candidate.candidate_id], built.target.target_id, candidate.method_family, {},
                          0.001, "ok", {"final_emission_ordinal": "0", "inline_evaluation_status": "complete"},
                          {"pdb_path": str(pdb)})
    built.archive.append(source)
    built.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    (L,) = built.evaluation_candidates()
    monkeypatch.setattr(built, "_verified_evaluation",
                        lambda *a, **k: ("key", {"plddt": .93, "i_pae": .1, "binder_scrmsd_ca": 1.}))
    record = ResultRecord("L1", [L.candidate_id, "src"], built.target.target_id, "structure_refilter",
                          {"pLDDT": 93., "iPAE": .1, "binder_scRMSD": 1.}, 0.01, "ok",
                          {"evaluation_status": "complete"}, {})
    row = built.annotate_result(record, L, None)
    assert row.bins["evaluation_status"] == "incomplete"
    assert "already judged by Complexa's own AF2 check" in row.bins["evaluation_identity_error"]
    assert "pLDDT" not in row.metrics
