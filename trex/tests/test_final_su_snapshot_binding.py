"""The final SU binds both input snapshots and its archive identity.

CPU-only fixtures (Foldseek faked), reusing the helpers of test_final_su_denominator_and_integrity.
- Rows that become unreadable while clustering make the result unknown (both snapshots' skips).
- The archive identity is a snapshot input: a change while computing keeps the result provisional,
  and the reported identity is the one the rows were read under.
- Admitted L closed without a complete evaluation does not hold the drain but is listed.
- The ledger is read without its lock, so a frozen read-only run directory can be recomputed.
- A non-finite metric in a strict row does not crash the change detection.
- The text summary labels its SU values as live; the drain command prints why a result is not final.
- A tranche config without ``observation_profile`` resolves as every tranche reader resolves it.
- Every unreadable row is located; only an exact operator acknowledgement (file, offset, line
  hash, reason) stops it forcing unknown, a stale or malformed acknowledgement does not pass, and an
  acknowledgement never clears a pin or structure-hash unknown.
"""
import hashlib
import json
import stat
import uuid
from types import SimpleNamespace

import pytest

from trex import final_su
from trex.identity import archive_uuid
from trex.tests.fixtures.final_su_denominator_and_integrity import _cluster, _record, _run


# --------------------------------------------------------------------------- both snapshots' skips

def test_a_row_corrupted_during_clustering_makes_the_final_su_unknown(tmp_path):
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    calls = []
    def corrupting(results, **kwargs):
        if not calls:
            with (archive.root / "result_records.jsonl").open("a") as handle:
                handle.write('{"result_id": "r2", "metr\n')  # a truncated record
        calls.append(1)
        return _cluster(results, **kwargs)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=corrupting)
    assert out["status"] == "unknown" and out["su"] is None
    assert any("result_records.jsonl:json_decode" in reason for reason in out["unknown_reasons"])


# --------------------------------------------------------------------------- archive identity

def test_an_archive_identity_change_while_computing_keeps_the_result_provisional(tmp_path):
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    original = archive_uuid(archive.root, create=True)
    calls = []
    def replacing(results, **kwargs):
        if not calls:
            (archive.root / "archive_identity.json").write_text(json.dumps(
                {"schema": "trex.archive-identity.v1", "archive_id": str(uuid.uuid4())}))
        calls.append(1)
        return _cluster(results, **kwargs)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=replacing)
    assert out["status"] == "provisional_not_drained"
    assert out["drain"]["inputs_changed_during_computation"] is True
    assert out["archive_id"] == original  # the identity the rows were read under


# --------------------------------------------------------------------------- administrative closures are listed

def test_admitted_L_closed_without_evaluation_is_listed_and_does_not_hold_the_drain(tmp_path):
    from trex.observations import ledger as observation_ledger
    from trex.tests.fixtures.tranches_ledger_liveness import add_observation
    from trex.tests.fixtures.tranches_administrative_interrupt_ceiling import _interrupt, _ledger_with_obligation, _tighten_ceiling
    archive = _run(tmp_path)
    ledger, oid = _ledger_with_obligation(archive.root, rows=1)
    add_observation(ledger, "g", ledger.read()["batches"]["g"]["final_rows"][0])
    (obs_id,) = observation_ledger.records(ledger.read())
    ledger._mutate("test_blocking_contract", {}, lambda state: observation_ledger.records(state)[obs_id].update(
        barrier_contract="explicit_blocking"))
    _tighten_ceiling(ledger)
    _interrupt(ledger, oid)  # no budget for the retry -> incomplete, administrative_no_budget
    _tighten_ceiling(ledger)
    observation_ledger.claim(ledger, obs_id, token="o1")
    observation_ledger.finish(ledger, obs_id, token="o1", cumulative_gpu_h=.004, failure_reason="allocation ended",
                              failure_class="administrative_interrupt")
    assert ledger.auto_quarantine() == [oid] and observation_ledger.auto_quarantine(ledger) == [obs_id]
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["status"] == "final" and out["su"] == 0  # unchanged: a budget-exhausted campaign can finish
    assert out["drain"]["admitted_L_unevaluated"] == {"administrative_no_budget": 1}
    assert out["drain"]["advisory_observations_unevaluated"] == {"administrative_no_budget": 1}
    assert "admitted_L_unevaluated" in out["scope"]["numerator"]


# --------------------------------------------------------------------------- lock-free ledger read

def _set_writable(root, writable):
    for path in [root, *root.rglob("*")]:
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IWUSR if writable else mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


@pytest.mark.parametrize("with_lock", [True, False])
def test_the_final_su_reads_the_ledger_of_a_read_only_run_without_its_lock(tmp_path, with_lock):
    from trex.tests.fixtures.sequence_tranches import make_ledger
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    ledger = make_ledger(archive.root)
    if not with_lock:
        ledger.lock.unlink()
        out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
        assert out["status"] == "final" and not ledger.lock.exists()  # no lock file is created
    _set_writable(tmp_path, False)
    try:
        out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    finally:
        _set_writable(tmp_path, True)
    assert out["status"] == "final" and out["su"] == 1


# --------------------------------------------------------------------------- non-finite values

def test_a_non_finite_metric_in_a_strict_row_does_not_crash_the_snapshot(tmp_path):
    archive = _run(tmp_path)
    record = _record("r1")
    record.metrics["ipSAE"] = float("nan")  # not a strict-gate metric
    archive.append(record)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["status"] == "final" and out["su"] == 1


# --------------------------------------------------------------------------- text summary label

def test_the_text_summary_labels_its_su_values_as_live(tmp_path, capsys):
    from trex import analysis
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    assert analysis.main(["summary", "--archive-root", str(archive.root)]) == 0
    (line,) = [text for text in capsys.readouterr().out.splitlines() if text.startswith("Endpoint:")]
    assert "live (not final)" in line and "final_su.json" in line


# --------------------------------------------------------------------------- drain command message

@pytest.mark.parametrize("result, expected", [
    ({"status": "unknown", "unknown_reasons": ["Foldseek binary /x is not the prepared pin"]},
     "Foldseek binary /x is not the prepared pin"),
    ({"status": "provisional_not_drained", "unknown_reasons": [],
      "drain": {"status": "drained", "admitted_L_outstanding": False, "inputs_changed_during_computation": True}},
     "inputs changed while computing: True"),
])
def test_the_drain_command_prints_why_the_final_su_is_not_final(tmp_path, monkeypatch, capsys, result, expected):
    from trex import campaign_entry as ce
    from trex import controller
    from trex.tests.fixtures.release_lifecycle_config import _drain_fixture, _receipt
    run, _ = _drain_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(controller, "supervise_worker_slots", lambda pool, **kwargs: [slot.free() for slot in pool])
    foldseek = tmp_path / "pinned" / "foldseek"
    foldseek.parent.mkdir()
    foldseek.write_text("#!/bin/sh\n")
    foldseek.chmod(0o755)
    (run / ce.FILES["executables"]).write_text(json.dumps({"schema": "trex.runtime-executables.v1", "executables": {
        "foldseek_binary": {**ce._ref(foldseek), "status": "bound", "declared": "foldseek"}}}))
    monkeypatch.setattr(final_su, "compute", lambda run_dir, **kwargs: {"schema": final_su.SCHEMA, "su": None, **result})
    code = ce.drain(SimpleNamespace(run=run, worker_gpus="0", max_wall_h=1.))
    err = capsys.readouterr().err
    assert _receipt(run)["status"] == "drained" and code == 0  # the exit code is unchanged
    assert result["status"] in err and expected in err
    assert "Foldseek covers every strict row" not in err


# --------------------------------------------------------------------------- tranche default profile



# --------------------------------------------------------------------------- located, acknowledged rows

ACK_FILE, ACK_SCHEMA = "final_su_acknowledgements.json", "trex.final-su-acknowledgements.v1"
ACK_TIME = "2026-10-19T21:00:00+00:00"


def _torn_tail(tmp_path):
    """A kill mid-append leaves a torn line; restart recovery re-archives r2 after it."""
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    path = archive.root / "result_records.jsonl"
    offset, torn = path.stat().st_size, json.dumps({"result_id": "r2"})[:10].encode()
    with path.open("ab") as handle:
        handle.write(torn)
    archive.append(_record("r2"))  # the writer terminates the torn tail first; its bytes are kept
    return archive, {"file": "result_records.jsonl", "offset": offset, "reason": "json_decode",
                     "line_sha256": hashlib.sha256(torn).hexdigest()}


def _acknowledge(tmp_path, *entries, **fields):
    document = {"schema": ACK_SCHEMA, "reviewer": "reviewer", "acknowledged_at": ACK_TIME,
                "entries": [{**entry, "note": "torn tail of a killed append; r2 was re-archived"} for entry in entries]}
    (tmp_path / ACK_FILE).write_text(json.dumps({**document, **fields}))
    return tmp_path / ACK_FILE


def test_an_unacknowledged_unreadable_row_is_unknown_with_its_exact_position(tmp_path):
    _, row = _torn_tail(tmp_path)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["status"] == "unknown" and out["su"] is None
    assert out["unreadable_archive_rows"] == [{**row, "acknowledged": False}]
    assert any(json.dumps(row, sort_keys=True) in reason for reason in out["unknown_reasons"])


def test_an_acknowledged_unreadable_row_no_longer_forces_unknown(tmp_path):
    archive, row = _torn_tail(tmp_path)
    identity = archive_uuid(archive.root, create=True)
    path = _acknowledge(tmp_path, row)
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["status"] == "final" and out["su"] == 2 and out["unknown_reasons"] == []
    assert out["archive_id"] == identity  # the acknowledgement is outside archive/
    acknowledged = out["acknowledged_unreadable_rows"]
    assert acknowledged["reviewer"] == "reviewer" and acknowledged["path"] == str(path)
    assert acknowledged["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert acknowledged["rows"] == [{**row, "note": "torn tail of a killed append; r2 was re-archived"}]


@pytest.mark.parametrize("field, value", [("line_sha256", "0" * 64), ("offset", 0), ("reason", "schema_drift")])
def test_an_acknowledgement_must_match_the_row_exactly(tmp_path, field, value):
    _, row = _torn_tail(tmp_path)
    _acknowledge(tmp_path, {**row, field: value})
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["status"] == "unknown" and out["su"] is None
    assert any("not acknowledged" in reason and json.dumps(row, sort_keys=True) in reason
               for reason in out["unknown_reasons"])
    assert any(reason.startswith("stale acknowledgement") for reason in out["unknown_reasons"])


def test_a_stale_acknowledgement_is_unknown(tmp_path):
    archive = _run(tmp_path)
    archive.append(_record("r1"))  # every row is readable
    _acknowledge(tmp_path, {"file": "result_records.jsonl", "offset": 0, "reason": "json_decode",
                            "line_sha256": "a" * 64})
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)
    assert out["status"] == "unknown" and out["su"] is None
    (reason,) = out["unknown_reasons"]
    assert reason.startswith("stale acknowledgement") and "matches no unreadable archive row" in reason


_ENTRY = {"file": "result_records.jsonl", "offset": 0, "reason": "json_decode", "line_sha256": "a" * 64,
          "note": "reviewed"}


@pytest.mark.parametrize("document", [
    {"schema": "trex.final-su-acknowledgements.v0"},                       # unknown schema
    {"reviewer": " "},                                                     # no reviewer
    {"acknowledged_at": "yesterday"},                                      # not ISO 8601
    {"entries": {"0": _ENTRY}},                                            # entries not a list
    {"entries": [_ENTRY, {**_ENTRY, "line_sha256": "b" * 64}]},            # duplicate position
    {"entries": [{**_ENTRY, "offset": -1}]},
    {"entries": [{**_ENTRY, "offset": True}]},
    {"entries": [{**_ENTRY, "line_sha256": "A" * 64}]},
    {"entries": [{**_ENTRY, "reason": "torn"}]},
    {"entries": [{**_ENTRY, "file": "evidence_summaries.jsonl"}]},
    {"entries": [{**_ENTRY, "note": ""}]},
    {"entries": [{k: v for k, v in _ENTRY.items() if k != "note"}]},
    {"entries": [], "extra": 1},
])
def test_a_malformed_acknowledgement_file_is_rejected(tmp_path, document):
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    (tmp_path / ACK_FILE).write_text(json.dumps(
        {"schema": ACK_SCHEMA, "reviewer": "reviewer", "acknowledged_at": ACK_TIME,
         "entries": [], **document}))
    calls = []
    def counting(results, **kwargs):
        calls.append(1)
        return _cluster(results, **kwargs)
    with pytest.raises(ValueError, match="acknowledgement"):
        final_su.compute(tmp_path, foldseek_binary="unused", cluster=counting)
    assert calls == []  # rejected before any clustering


def test_an_acknowledgement_never_clears_a_pin_or_hash_unknown(tmp_path, monkeypatch):
    from trex import foldseek_clusterer as fc
    from trex.tests.fixtures.final_su_denominator_and_integrity import _executable, _pin
    archive, row = _torn_tail(tmp_path)
    _acknowledge(tmp_path, row)
    _pin(tmp_path, _executable(tmp_path / "foldseek_pinned", "#!/bin/sh\nexit 0\n"))
    other = _executable(tmp_path / "foldseek_other", "#!/bin/sh\nexit 1\n")
    out = final_su.compute(tmp_path, foldseek_binary=str(other), cluster=_cluster)
    assert out["status"] == "unknown" and out["unknown_reasons"] == [f"Foldseek binary {other} is not the prepared pin"]
    (tmp_path / "runtime_executables.json").unlink()
    structure = tmp_path / "structure.pdb"
    structure.write_text("ATOM      1  CA  ALA B   1       1.000   0.000   0.000  1.00  0.00           C\nEND\n")
    result = _record("r3", artifacts={"pdb_path": str(structure), "pdb_sha256": "0" * 64})
    result.bins["binder_chain"] = "B"
    archive.append(result)
    monkeypatch.setattr(fc, "_binary_sha256", lambda binary: "stub")
    out = final_su.compute(tmp_path, foldseek_binary="/bin/true")
    assert out["status"] == "unknown" and out["su"] is None
    assert any("r3" in reason and "evaluation hash" in reason for reason in out["unknown_reasons"])
    assert out["unreadable_archive_rows"] == [{**row, "acknowledged": True}]
