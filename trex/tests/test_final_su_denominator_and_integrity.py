"""The reported final SU and its denominator.

CPU-only fixtures (Foldseek faked or a stub executable).
- The denominator is the campaign worker-wall GPU-h at the stop decision, captured before the
  exit settlement and drain, written by the cheap checkpoint writer and read by resume and final.
- A TM row reports SU only when its pass is complete; a missing headline exits nonzero.
- Unreadable archive rows, a structure that changed since evaluation, a Foldseek binary other
  than the prepared pin or an ambient profile cannot produce a final SU.
- Archive or ledger changes during the computation keep it provisional; a metadata-only ledger
  revision is not an input change.
"""
import hashlib
import json
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex import controller, final_su
from trex.archive import Archive
from trex.evaluation_policy import ResolvedEvaluationPolicy, legacy_baseline, record_binding
from trex.schemas import ActionCandidate, ResultRecord
from trex.tests.fixtures.tranche_loop_async import harness  # noqa: F401 - pytest fixture

from trex.tests.fixtures.final_su_denominator_and_integrity import (  # noqa: F401
    STRICT_BINS,
    STRICT_POLICY,
    _record,
    _run,
    _close_cutoff,
    _cluster,
    _structure_run,
    _pin,
    _executable,
)


# --------------------------------------------------------------------------- completeness and exit code

def test_a_partial_pass_reports_no_su_at_any_tm_and_the_cli_fails(tmp_path, monkeypatch):
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    archive.append(_record("r2"))
    monkeypatch.setattr("trex.foldseek_clusterer.cluster_archive_pdbs", lambda results, **kwargs: SimpleNamespace(
        status="ok", n_structures=2, cluster_by_result_id={"r1": "r1"}))
    code = final_su.main([str(tmp_path), "--out", str(tmp_path / "final_su.json")])
    out = json.loads((tmp_path / "final_su.json").read_text())
    assert out["su"] is None and all(row["su"] is None for row in out["by_tm"].values())
    assert code != 0


def test_an_empty_strict_pool_is_a_known_zero(tmp_path):
    _run(tmp_path)
    _close_cutoff(tmp_path)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["status"] == "final_at_cutoff" and out["su"] == 0


# --------------------------------------------------------------------------- input integrity

@pytest.mark.parametrize('payload',['[]','null','37','"text"'])
@pytest.mark.parametrize('cls,filename',[(ResultRecord,'result_records.jsonl'),(ActionCandidate,'action_candidates.jsonl')])
def test_complete_non_object_record_is_an_explicit_schema_error(tmp_path,payload,cls,filename):
    archive=_run(tmp_path);path=archive.root/filename;path.write_text(payload+'\n');before=path.read_bytes()
    with pytest.raises(ValueError,match='Invalid .* record'):
        list(archive.iter_records(cls))
    assert path.read_bytes()==before



def test_complete_malformed_result_row_reports_its_location(tmp_path):
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    with (archive.root / "result_records.jsonl").open("a") as handle:
        handle.write("[]\n")
    with pytest.raises(ValueError, match=r"Invalid ResultRecord record at .*result_records\.jsonl:2: expected an object"):
        final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)




def test_a_structure_changed_since_evaluation_makes_the_final_su_unknown(tmp_path, monkeypatch):
    from trex import foldseek_clusterer as fc
    path = _structure_run(tmp_path)
    path.write_text(path.read_text().replace("1.000", "9.000"))  # same size, other coordinates
    monkeypatch.setattr(fc, "_binary_sha256", lambda binary: "stub")
    out = final_su.compute(tmp_path, foldseek_binary="/bin/true")
    assert out["status"] == "unknown" and out["su"] is None
    assert any("r1" in reason for reason in out["unknown_reasons"])


def test_the_hash_and_the_clustered_binder_come_from_the_same_bytes(tmp_path, monkeypatch):
    """The file changes after its hash was taken; the extraction reads the hashed bytes, not the new ones."""
    from trex import foldseek_clusterer as fc
    path = _structure_run(tmp_path)
    evaluated = hashlib.sha256(path.read_bytes()).hexdigest()
    original_extract, extracted = fc._write_chain_only_pdb, []
    def extract(source, dest, **kwargs):
        path.write_text(path.read_text().replace("1.000", "9.000"))  # changes the original after the hash
        result = original_extract(source, dest, **kwargs)
        extracted.append(dest.read_text())
        return result
    monkeypatch.setattr(fc, "_binary_sha256", lambda binary: "stub")
    monkeypatch.setattr(fc, "_write_chain_only_pdb", extract)
    clusters = fc.cluster_structure_files({"r1": (path, "B")}, target_id="T", foldseek_binary="/bin/true")
    assert "1.000" in extracted[0]  # the hashed bytes, matching the receipt's 1.000 hash
    assert clusters.provenance["inputs"]["r1"]["structure_sha256"] == evaluated


def test_the_foldseek_binary_must_be_the_prepared_pin(tmp_path):
    archive = _run(tmp_path)
    archive.append(_record())
    pinned = _executable(tmp_path / "foldseek_pinned", "#!/bin/sh\nexit 0\n")
    other = _executable(tmp_path / "foldseek_other", "#!/bin/sh\nexit 1\n")
    _pin(tmp_path, pinned)
    _close_cutoff(tmp_path)
    out = final_su.compute(tmp_path, foldseek_binary=str(other), cluster=_cluster)
    assert out["status"] == "unknown" and out["su"] is None  # checked by the computation itself, not only by readout
    assert out["foldseek_pin"]["status"] == "differs_from_prepare_pin"
    out = final_su.compute(tmp_path, foldseek_binary=str(pinned), cluster=_cluster)
    assert out["status"] == "final_at_cutoff" and out["foldseek_pin"]["status"] == "verified"
    (tmp_path / "runtime_executables.json").unlink()
    _close_cutoff(tmp_path)
    out = final_su.compute(tmp_path, foldseek_binary=str(other), cluster=_cluster)
    assert out["status"] == "final_at_cutoff" and out["foldseek_pin"]["status"] == "unverified_no_prepare_pin"


# --------------------------------------------------------------------------- snapshot state

def test_an_append_during_clustering_keeps_the_result_provisional(tmp_path):
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    _close_cutoff(tmp_path)
    calls = []
    def appending(results, **kwargs):
        if not calls:
            archive.append(_record("r2"))
        calls.append(1)
        return _cluster(results, **kwargs)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=appending)
    assert out["status"] == "provisional_cutoff" and out["su"] == 1


def _ledger_run(tmp_path):
    from trex.tests.fixtures.sequence_tranches import make_ledger
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    return make_ledger(archive.root)


def test_a_metadata_only_ledger_revision_is_not_an_input_change(tmp_path):
    ledger = _ledger_run(tmp_path)
    def touching(results, **kwargs):
        ledger._mutate("probe_metadata", {}, lambda state: state.__setitem__("paused_routes", {"x": "note"}))
        return _cluster(results, **kwargs)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=touching)
    assert out["drain"]["inputs_changed_during_computation"] is False and out["su"] == 1


def test_newly_admitted_L_keeps_the_result_provisional(tmp_path):
    from trex.tests.fixtures.sequence_tranches import reserve, row
    ledger = _ledger_run(tmp_path)
    _close_cutoff(tmp_path)
    def admitting(results, **kwargs):
        if not ledger.read()["batches"]:
            reserve(ledger)
            ledger.offer("g", rows=[row(ledger, 0)])
        return _cluster(results, **kwargs)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=admitting)
    assert out["status"] == "provisional_cutoff" and out["su"] == 1


# --------------------------------------------------------------------------- denominator

def test_the_stop_cutoff_is_written_before_the_exit_settlement(harness, monkeypatch):
    from trex.execution.progress_checkpoint import read_controller_checkpoint
    harness.release.set()
    loop = harness.make("sync")
    loop.elapsed_offset_h, loop.started_monotonic = 1.0, time.monotonic() - 1800.0
    seen = []
    loop.unsettled = [object()]
    monkeypatch.setattr(loop, "_settle", lambda: seen.append(read_controller_checkpoint(harness.archive)))
    loop._exit_records()
    assert seen and seen[0] is not None, "the stop cutoff exists before settlement retries"
    assert seen[0]["elapsed_wall_h"] == pytest.approx(1.5, abs=.01)
    assert seen[0]["elapsed_basis"] == "campaign_stop"


def test_resume_and_final_su_read_the_same_cumulative_cutoff(tmp_path):
    from trex.execution.progress_checkpoint import write_stop_checkpoint
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    for elapsed in (1.0, 2.5):  # two segments: stop at 1.0 h, resume, stop at 2.5 h cumulative
        write_stop_checkpoint(archive, target_id="T", round_id=3, elapsed_wall_h=elapsed, maximum_wall_hours=48.,
                              worker_gpu_count=3, latest_state=None)
        assert controller._archive_resume_state(archive, target_id="T") == (3, pytest.approx(elapsed))
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["allocated_worker_gpu_h_total"] == pytest.approx(7.5)
    assert out["run_su_per_allocated_worker_gpu_h_total"] == pytest.approx(1 / 7.5)
    assert out["denominator"]["basis"] == "campaign_stop_cutoff"
    assert "worker-wall" in out["scope"]["denominator"].lower()


def test_a_periodic_checkpoint_is_an_estimate_and_missing_timing_keeps_the_su(tmp_path):
    from trex.execution.progress_checkpoint import write_controller_checkpoint
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["su"] == 1 and out["allocated_worker_gpu_h_total"] is None and out["denominator"]["basis"] == "unavailable"
    write_controller_checkpoint(archive, target_id="T", round_id=2, elapsed_wall_h=2.0, remaining_wall_h=1.,
                                evidence={"worker_wall_gpu_count": 4})
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["allocated_worker_gpu_h_total"] == pytest.approx(8.0)
    assert out["denominator"]["basis"] == "periodic_checkpoint_estimate"


def test_a_forced_checkpoint_writes_one_elapsed_value():
    from trex.execution.progress_checkpoint import (ProgressCheckpointDependencies, ProgressCheckpointRequest,
                                                    build_cheap_checkpoint_evidence, refresh_progress_checkpoint)
    write = MagicMock(return_value=Path("/unused/checkpoint.json"))
    deps = ProgressCheckpointDependencies(
        score_conversion_feedback_inflight=lambda *args: False, capture_current_work=lambda *args: {},
        run_live_tick=lambda *args, **kwargs: {}, charged_gpu_count=lambda: 4,
        build_cheap_evidence=build_cheap_checkpoint_evidence, write_checkpoint=write)
    request = ProgressCheckpointRequest(
        archive=SimpleNamespace(root=Path("/unused"), latest_evidence=lambda: None),
        target=SimpleNamespace(target_id="T"), worker_slots=(), pending_candidate_ids=(), live_tick_config=None,
        round_id=1, elapsed_wall_hours=1.5, maximum_wall_hours=4, elapsed_offset_hours=1,
        controller_started_monotonic=100, worker_gpu_count=3, latest_state=None, last_checkpoint_at=0,
        interval_seconds=0)
    refresh_progress_checkpoint(request, deps, wall_clock=lambda: 1000, monotonic_clock=lambda: 3700)
    assert write.call_args.kwargs["elapsed_wall_h"] == write.call_args.kwargs["evidence"]["elapsed_wall_h"]


# --------------------------------------------------------------------------- Foldseek input names

def test_result_ids_with_the_same_safe_stem_are_clustered_separately(tmp_path, monkeypatch):
    from trex import foldseek_clusterer as fc
    stub = _executable(tmp_path / "foldseek", "#!/bin/sh\n"
                       "for f in \"$2\"/*.pdb; do s=$(basename \"$f\" .pdb); printf '%s\\t%s\\n' \"$s\" \"$s\"; done"
                       " > \"$3_cluster.tsv\"\n")
    monkeypatch.setattr(fc, "_binary_sha256", lambda binary: "stub")
    structures = {}
    for rid in ("a/b", "a_b"):  # both sanitise to "a_b"
        path = tmp_path / f"{rid.replace('/', '-')}.pdb"
        path.write_text("ATOM      1  CA  ALA B   1       1.000   0.000   0.000  1.00  0.00           C\nEND\n")
        structures[rid] = (path, "B")
    clusters = fc.cluster_structure_files(structures, target_id="T", foldseek_binary=str(stub))
    assert set(clusters.cluster_by_result_id) == {"a/b", "a_b"}  # neither file overwrites the other


# --------------------------------------------------------------------------- live values

def test_the_analysis_summary_labels_its_su_values_as_live(tmp_path):
    from trex.analysis import campaign_summary
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    summary = campaign_summary(archive.root)
    assert summary["endpoint"]["scope"].startswith("live (not final)")
    assert summary["budget"]["scope"].startswith("live (not final)")
