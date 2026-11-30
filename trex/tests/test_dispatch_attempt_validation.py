"""Attempt is optional diagnostic metadata; archive reads never repair raw facts."""

import json
from types import SimpleNamespace

import pytest

from trex.archive import Archive
from trex.execution.worker_receipts import observe_worker, restore_dispatch_records
from trex.schemas import ActionCandidate, DispatchRecord

from trex.tests.fixtures.launch_validation_integrity import _dispatch, _launch, _validate


@pytest.mark.parametrize("status", (
    "started", "dispatch_failed", "parse_failed", "dispatch_deferred",
))
@pytest.mark.parametrize("attempt", (None, 1, 3))
def test_valid_attempts_preserve_raw_and_typed_value(tmp_path, status, attempt):
    dispatch = _dispatch(status=status)
    dispatch["attempt"] = attempt
    report = _validate(tmp_path, [_launch()], [dispatch])
    assert report["ok"], report["errors"]
    path = tmp_path / "dispatch_records.jsonl"
    before = path.read_bytes()
    rows = list(Archive(tmp_path).iter_records(DispatchRecord))
    assert len(rows) == 1
    assert rows[0].attempt == attempt
    assert type(rows[0].attempt) is type(attempt)
    assert path.read_bytes() == before


@pytest.mark.parametrize("attempt", (
    True, False, "1", "null", 1.0, 0, -1, -100, [], {},
))
def test_invalid_attempt_is_reported_without_coercion_or_raw_rewrite(tmp_path, attempt):
    dispatch = _dispatch()
    dispatch["attempt"] = attempt
    report = _validate(tmp_path, [_launch()], [dispatch])
    assert not report["ok"]
    errors = [error for error in report["errors"] if "field 'attempt'" in error]
    assert len(errors) == 1
    assert "dispatch_records.jsonl:record 1" in errors[0]


def test_omitted_historical_attempt_keeps_default_without_inserting_raw_value(tmp_path):
    dispatch = _dispatch()
    dispatch.pop("attempt")
    report = _validate(tmp_path, [_launch()], [dispatch])
    assert report["ok"], report["errors"]
    path = tmp_path / "dispatch_records.jsonl"
    before = path.read_bytes()
    rows = list(Archive(tmp_path).iter_records(DispatchRecord))
    assert rows[0].attempt == 1
    assert type(rows[0].attempt) is int
    assert "attempt" not in json.loads(before)
    assert path.read_bytes() == before


@pytest.mark.parametrize("attempt", (None, 1, 3))
def test_append_round_trip_keeps_explicit_attempt(tmp_path, attempt):
    archive = Archive(tmp_path)
    record = DispatchRecord("D1", "T1", "C1", "dispatch_deferred", attempt=attempt)
    archive.append(record)
    path = tmp_path / "dispatch_records.jsonl"
    before = path.read_bytes()
    assert json.loads(before)["attempt"] == attempt
    assert list(archive.iter_records(DispatchRecord)) == [record]
    assert path.read_bytes() == before


@pytest.mark.parametrize("attempt", (None, 3, "omitted"))
def test_worker_receipt_restore_preserves_attempt_and_does_not_duplicate(tmp_path, attempt):
    archive = Archive(tmp_path / "archive")
    candidate = ActionCandidate("C1", [], None, "rfd4_proteina", {})
    archive.append(candidate)
    out = archive.root / "worker_outputs" / "launch" / "results"
    out.mkdir(parents=True)
    expected = 1 if attempt == "omitted" else attempt
    dispatch = DispatchRecord(
        "D1", "T1", "C1", "started", attempt=expected,
        worker_slot="0", output_dir=str(out), worker_started_at=100.,
    )
    slot = SimpleNamespace(
        proc=SimpleNamespace(), cand=candidate, out_dir=out, launched_at=100.,
        tick_id="T1", slot_id=0, gpu_id="0", dispatch_record=dispatch,
    )
    observe_worker(slot, now=160., return_code=0)
    path = out / "trex_worker_state.json"
    if attempt == "omitted":
        receipt = json.loads(path.read_text())
        receipt["dispatch_record"].pop("attempt")
        path.write_text(json.dumps(receipt))
    before = path.read_bytes()
    restore_dispatch_records(archive)
    dispatch_path = archive.root / "dispatch_records.jsonl"
    saved = dispatch_path.read_bytes()
    restore_dispatch_records(archive)
    rows = list(archive.iter_records(DispatchRecord))
    assert len(rows) == 1
    assert rows[0] == dispatch
    assert rows[0].attempt == expected
    assert type(rows[0].attempt) is type(expected)
    assert path.read_bytes() == before
    assert dispatch_path.read_bytes() == saved
