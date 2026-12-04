"""Strict binder scRMSD under ``canonical_af2_structural`` is the binder self-aligned fit.

A Complexa design's value comes from the prediction of Complexa's own AF2 check (the runtime
overlay records the predicted binder CA coordinates in its receipt); it equals the canonical
L value for the same prediction, and a receipt without the prediction gives no strict RMSD.
"""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_DEFAULT_PROFILE as NEW

TARGET = [(0., 0., 0.), (3.8, 0., 0.), (5., 3.5, 0.)]
BINDER = [(0., 0., 8.), (3.8, 0., 8.5), (4.5, 3.6, 9.), (1.2, 5.1, 10.)]


def _design(path):
    rows = [("A", i, "ALA", xyz) for i, xyz in enumerate(TARGET, 1)]
    rows += [("B", i, "GLY", xyz) for i, xyz in enumerate(BINDER, 1)]
    path.write_text("".join(f"ATOM  {n:5d}  CA  {aa} {c}{r:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C  \n"
                            for n, (c, r, aa, (x, y, z)) in enumerate(rows, 1)) + "END\n")
    return path


def _predicted_binder():
    """A rigidly moved, slightly perturbed copy of the design binder (float32, as ColabDesign)."""
    theta = .4
    rotation = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
    moved = np.asarray(BINDER) @ rotation.T + [7., -3., 2.]
    moved[2] += [.3, -.2, .1]
    return moved.astype(np.float32)


def _row(tmp_path, monkeypatch, *, coordinates=True, target_length=3):
    from trex.af2_protocol import refilter_protocol
    from trex.output_parsers.complexa import parse_complexa_output
    from trex.output_parsers.types import ParserContext
    import csv
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", NEW)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    out = tmp_path / "out"
    out.mkdir()
    pdb = _design(out / "s0.pdb")
    values = {"sample_type": "final", "af2folding_plddt_log": "0.93", "af2folding_i_pae": "0.1",
              "af2folding_rmsd": "9.0", "af2folding_i_ptm_log": "0.85"}
    with (out / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pdb_path", *values])
        writer.writeheader()
        writer.writerow({"pdb_path": str(pdb), **values})
    ctx = ParserContext(target_id="T", runtime_bucket_id="rb", candidate_id="cand", parent_ids=["cand"],
                        method_family="complexa_beam", tick_id="t1")
    (record,) = parse_complexa_output(out, ctx)
    progress = tmp_path / "progress" / "af2_progress.jsonl"
    directory = progress.parent / "af2_protocol_receipts"
    directory.mkdir(parents=True)
    receipt = {"candidate_id": "cand", "pdb_path": str(tmp_path / "tmp.pdb"), "timestamp": 2.,
               "pdb_sha256": hashlib.sha256(pdb.read_bytes()).hexdigest(), "launch_protocol_id": "launch",
               "backprop": False, "use_initial_atom_pos": False,
               "actual": refilter_protocol("af2_refold", model_names=["model_3_multimer_v3"], num_recycles=3,
                                           use_initial_guess=True)}
    if coordinates:
        receipt.update(target_length=target_length,
                       prediction_binder_CA=[[float(v) for v in row] for row in _predicted_binder()])
    (directory / "receipt.json").write_text(json.dumps(receipt))
    slot = SimpleNamespace(proc=SimpleNamespace(_trex_progress_path=progress, _trex_progress_protocol_id="launch"),
                           cand=SimpleNamespace(candidate_id="cand", config_delta={}), launched_at=0.)
    return record, slot, pdb


def test_inline_scrmsd_is_the_binder_self_aligned_fit_of_the_receipt_prediction(tmp_path, monkeypatch):
    from trex.af2_observation import binder_self_aligned_rmsd
    from trex.af2_protocol import annotate_native_result
    record, slot, _ = _row(tmp_path, monkeypatch)
    assert record.metrics["binder_scRMSD"] == pytest.approx(9.)  # Complexa's own value
    row = annotate_native_result(slot, record, campaign_seed=3)
    expected = binder_self_aligned_rmsd(_predicted_binder(), BINDER)
    assert 0 < expected < 1 and row.metrics["binder_scRMSD"] == pytest.approx(expected, abs=1e-6)
    assert row.metrics["complexa_native_binder_scRMSD"] == pytest.approx(9.)  # kept as a diagnostic
    assert row.bins["inline_binder_chain"] == "B" and row.bins["af2_model_source"] == "receipt"
    assert row.metrics["pLDDT"] == record.metrics["pLDDT"] and row.metrics["iPAE"] == record.metrics["iPAE"]


@pytest.mark.parametrize("change", [{"coordinates": False}, {"target_length": 4}])
def test_without_a_matching_prediction_the_row_has_no_strict_rmsd(tmp_path, monkeypatch, change):
    from trex.af2_protocol import annotate_native_result
    record, slot, _ = _row(tmp_path, monkeypatch, **change)
    row = annotate_native_result(slot, record, campaign_seed=3)
    assert "binder_scRMSD" not in row.metrics and row.bins["inline_binder_aligned_rmsd"] == "missing"
    assert "inline_binder_chain" not in row.bins


def test_a_transient_receipt_read_error_is_retried_not_annotated_as_missing(tmp_path, monkeypatch):
    """A storage hiccup on the receipt read is a retryable StorageWriteError; the next pass measures the row."""
    from pathlib import Path
    from trex.af2_protocol import annotate_native_result
    from trex.identity import StorageWriteError
    record, slot, _ = _row(tmp_path, monkeypatch)
    original, failed = Path.read_text, []
    def flaky(self, *args, **kwargs):  # one EIO on the first receipt read
        if self.name == "receipt.json" and not failed:
            failed.append(self)
            raise OSError(5, "Input/output error")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", flaky)
    with pytest.raises(StorageWriteError):
        annotate_native_result(slot, record, campaign_seed=3)
    assert failed and "binder_scRMSD" in annotate_native_result(slot, record, campaign_seed=3).metrics


@pytest.mark.parametrize("read", ["sha", "parse"])
def test_a_transient_design_read_error_is_retried_not_annotated_as_missing(tmp_path, monkeypatch, read):
    """An EIO on the final PDB (its sha read or its parse for the RMSD) is retried; the next pass measures the row."""
    from pathlib import Path
    from Bio.PDB import PDBParser
    from trex.af2_protocol import annotate_native_result
    from trex.identity import StorageWriteError
    record, slot, _ = _row(tmp_path, monkeypatch)
    owner, name = (Path, "read_bytes") if read == "sha" else (PDBParser, "get_structure")
    original, failed = getattr(owner, name), []
    def flaky(self, *args, **kwargs):  # one EIO on the first design read
        if not failed:
            failed.append(self)
            raise OSError(5, "Input/output error")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(owner, name, flaky)
    with pytest.raises(StorageWriteError):
        annotate_native_result(slot, record, campaign_seed=3)
    assert failed and "binder_scRMSD" in annotate_native_result(slot, record, campaign_seed=3).metrics


def test_inline_value_equals_the_canonical_L_value_for_the_same_prediction(tmp_path, monkeypatch):
    """The canonical L recomputes from its saved arrays (target then binder CA, as ColabDesign)."""
    from trex.af2_observation import ca_reference, recompute
    from trex.af2_protocol import annotate_native_result
    from trex.tests.fixtures.af2_observation_target_frame_rmsd import _arrays
    record, slot, pdb = _row(tmp_path, monkeypatch)
    inline = annotate_native_result(slot, record, campaign_seed=3).metrics["binder_scRMSD"]
    reference, _ = ca_reference(pdb, "A", "B")  # the L's frozen-input reference
    prediction = np.vstack([np.asarray(TARGET) + [1., 2., 3.], _predicted_binder()])
    arrays = _arrays(reference, prediction, len(TARGET))
    assert recompute(arrays, NEW)["binder_scrmsd_ca"] == pytest.approx(inline, abs=1e-9)
    assert recompute(arrays, NEW) == recompute(arrays, STRUCTURAL_BINDER_PROFILE)


def test_annotation_requires_the_binder_aligned_value_of_the_verified_binder_chain(tmp_path, monkeypatch):
    from trex.tests.fixtures.canonical_af2_structural import complexa_record, controller
    built, candidate, pdb, _ = controller(tmp_path, monkeypatch, family="complexa_beam", candidate_id="cx")
    row = built.annotate_result(complexa_record(candidate, "r1", pdb), candidate, None)
    assert row.bins["inline_evaluation_status"] == "complete"
    for bins in ({"inline_binder_chain": "A"}, {"inline_binder_chain": None}):
        record = complexa_record(candidate, "r2", pdb, bins=bins)
        if bins["inline_binder_chain"] is None:
            record.bins.pop("inline_binder_chain")
        failed = built.annotate_result(record, candidate, None)
        assert failed.bins["inline_evaluation_status"] == "failed" and "binder_scRMSD" not in failed.metrics
