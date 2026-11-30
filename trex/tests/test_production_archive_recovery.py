"""Crash-tail recovery must preserve later results, costs and duplicate guards."""
from dataclasses import replace

import pytest

from trex.archive import Archive
from trex.schemas import ResultRecord
from trex.tests.fixtures.archive import _result


@pytest.mark.parametrize("tail", [b'{"result_id":', b'{"result_id":"broken\xe2'])
def test_restart_after_torn_append_does_not_swallow_next_result(tmp_path, tail):
    archive = Archive(tmp_path)
    archive.append(_result("before"))
    path = tmp_path / "result_records.jsonl"
    before = path.read_bytes() + tail
    path.write_bytes(before)  # Simulate SIGKILL mid-write, not a catchable OSError.
    restarted = Archive(tmp_path)
    restarted.append(_result("after"))
    records = list(restarted.iter_records(ResultRecord))
    assert [r.result_id for r in records] == ["before", "after"]
    assert sum(r.gpu_h for r in records) == 2.0
    assert path.read_bytes().startswith(before + b"\n")  # Never erase evidence.
    assert sum(restarted.read_skip_counts().values()) == 1
    with pytest.raises(ValueError, match="duplicate"):
        Archive(tmp_path).append(_result("after"))


def test_long_run_restart_cost_conservation(tmp_path):
    # Accelerated lifecycle test, NOT an N-day GPU/model soak claim.
    for epoch in range(12):
        archive = Archive(tmp_path)
        for i in range(25):
            archive.append(replace(_result(f"r{epoch}_{i}"), gpu_h=0.125))
        path = tmp_path / "result_records.jsonl"
        with path.open("ab") as handle:
            handle.write(b'{"interrupted":')
    archive = Archive(tmp_path)
    archive.append(replace(_result("last"), gpu_h=0.125))
    rows = list(archive.iter_records(ResultRecord))
    assert len(rows) == len({r.result_id for r in rows}) == 301
    assert sum(r.gpu_h for r in rows) == 301 * 0.125
    assert archive.read_skip_counts() == {"result_records.jsonl:json_decode": 12}
