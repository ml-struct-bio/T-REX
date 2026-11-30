"""A missing native result after termination must retain the observed cause."""
import time
import hashlib
import pytest

from trex import controller
from trex.archive import Archive
from trex.schemas import DispatchRecord, ResultRecord
from trex.execution.failure_evidence import summarize_failures
from trex.execution_diagnostics import with_failure_counts
from trex.tests.fixtures.controller_integration_failure_reproductions import slot_at, record
from trex.execution.worker_accounting import append_charged_result


@pytest.mark.parametrize("reason,category", [
    ("resource_lease_expired:resource_watch", "resource_limit"),
    ("scientific_stop:review", "scientific_stop"),
    ("operator_shutdown", "operator_interrupt"),
])
def test_parse_exception_preserves_termination_and_cost(tmp_path, monkeypatch, reason, category):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    slot.proc.returncode = -15
    slot.interruption_reason = reason
    log = tmp_path / "selected-worker.log"
    log_bytes = b"old content\n" * 10000 + b"CUDA out of memory: incidental log text\n"
    log.write_bytes(log_bytes)
    slot.proc._trex_worker_log_path = str(log)
    append_charged_result(archive, slot, record(slot), observed_at=time.time())
    monkeypatch.setattr(controller.time, "time", lambda: 136)
    controller._append_parse_failed_dispatch_record(
        archive, slot, "FileNotFoundError: native/result.json", target_id="fixture")
    controller._append_parse_failed_dispatch_record(
        archive, slot, "FileNotFoundError: native/result.json", target_id="fixture")
    rows = list(Archive(tmp_path).iter_records(ResultRecord))
    failure = rows[-1]
    assert failure.bins["return_code"] == "-15"
    assert failure.bins["failure_category"] == category
    assert failure.exit_status == "interrupted"
    assert len(rows) == 2
    assert sum(row.gpu_h for row in rows) == pytest.approx(.010)

    expected_hash = hashlib.sha256(log_bytes[-65536:]).hexdigest()
    assert failure.bins["secondary_parser_error"] == "FileNotFoundError: native/result.json"
    assert failure.bins["failure_excerpt"] == reason
    assert failure.artifacts["worker_log"] == str(log)
    assert failure.artifacts["failure_log_tail_sha256"] == expected_hash
    assert len(list(Archive(tmp_path).iter_records(DispatchRecord))) == 1
    counts, details = summarize_failures(rows)
    operational = with_failure_counts({}, rows)
    assert operational["by_family"]["fake_generator"]["failure_categories"] == counts
    if category == "operator_interrupt":
        assert failure.bins["failure_category"] == category
        assert category not in counts
        assert not details
    else:
        [recent] = details
        assert recent["category"] == category
        assert recent["result_id"] == failure.result_id
        assert recent["excerpt"] == (
            f"Controller stop reason: {reason}\n"
            "Secondary parser error: FileNotFoundError: native/result.json")
        assert recent["worker_log"] == str(log)
        assert recent["log_tail_sha256"] == expected_hash



@pytest.mark.parametrize("observed_code", [0, None, False])
def test_parse_exception_records_only_an_observed_integer_code(tmp_path, monkeypatch, observed_code):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    slot.proc.returncode = observed_code
    monkeypatch.setattr(controller.time, "time", lambda: 136)
    controller._append_parse_failed_dispatch_record(
        archive, slot, "FileNotFoundError: native/result.json", target_id="fixture")
    failure = list(archive.iter_records(ResultRecord))[-1]
    if observed_code is None or type(observed_code) is bool:
        assert "return_code" not in failure.bins
    else:
        assert failure.bins["return_code"] == "0"
    assert "failure_return_code" not in failure.bins
    assert failure.bins["failure_category"] == "parser"
    assert failure.exit_status == "no_artifacts"
