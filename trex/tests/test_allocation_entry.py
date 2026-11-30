"""Early scheduler facts survive failures before scientific controller startup."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from trex.archive import Archive
from trex.execution import allocation_accounting as accounting
from trex.execution import allocation_entry as entry
from trex.execution.tranche_controller import TrancheController
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401


def _receipt(job="900001", *, start=1000., count=4, source="scheduler_receipt"):
    return {"job_id": job, "start": start, "end": None, "allocated_gpu_count": count,
            "state": "RUNNING", "source": source}


def test_early_entry_does_not_create_scientific_ledger_and_is_immutable(tmp_path):
    root = tmp_path / "archive"
    first = entry.record(root, job_id="900001", reader=lambda job: _receipt(source="current_scheduler_environment"))
    path, = (root / "allocation_receipts").glob("*.json")
    original = path.read_bytes()
    again = entry.record(root, job_id="900001", reader=lambda job: _receipt())
    assert first == again and path.read_bytes() == original
    assert entry.load(root) == [{k: v for k, v in first.items() if k != "sha256"}]
    assert not (root / "sequence_tranches.json").exists()
    assert not (root / "run_provenance.json").exists()
    with pytest.raises(ValueError, match="GPU count"):
        entry.record(root, job_id="900001", reader=lambda job: _receipt(count=3))
    assert path.read_bytes() == original


def test_simultaneous_identical_entry_is_one_receipt(tmp_path):
    root = tmp_path / "archive"
    with ThreadPoolExecutor(max_workers=4) as workers:
        values = list(workers.map(
            lambda _: entry.record(root, job_id="900001", reader=lambda job: _receipt()),
            range(8)))
    assert len(list((root / "allocation_receipts").glob("*.json"))) == 1
    assert all(value == values[0] for value in values)


def test_allocation_killed_before_controller_begin_is_charged_after_gap(bridge, tmp_path):
    original, _, _ = bridge
    root = tmp_path / "failed-before-controller"
    first = _receipt()
    second = _receipt("900002", start=1000. + (6 + 24) * 3600)
    rows = {"900001": first, "900002": second}
    reader = lambda job: dict(rows[job])
    entry.record(root, reader=reader, job_id="900001")
    assert not (root / "sequence_tranches.json").exists()
    # Six allocated hours were used before a preflight/startup failure; no
    # controller or provenance existed. The next job starts 24 unbilled hours later.
    first.update(end=first["start"] + 6 * 3600, state="CANCELLED")
    entry.record(root, reader=reader, job_id="900002")
    adapter = TrancheController(Archive(root), target=original.target,
        target_pdb=original.target_pdb, config={**original.config, "total_gpu_h": 48.})
    begun = accounting.begin(adapter, max_wall_h=12., worker_gpu_count=4,
        allocated_gpu_count=4, deadline=second["start"] + 12 * 3600,
        now=second["start"], reader=reader, job_id="900002")
    assert begun["allocated_gpu_h"] == 24.
    assert begun["remaining_gpu_h"] == 24.
    assert begun["budget_deadline"] == second["start"] + 6 * 3600
    assert len(adapter.ledger.read()["allocation_accounting"]["allocations"]) == 2
    finished = accounting.summary(adapter.ledger.read(), now=second["start"] + 6 * 3600)
    assert finished["allocated_gpu_h"] == 48. and finished["remaining_gpu_h"] == 0.


def test_prepared_batch_records_entry_before_verification_and_does_not_submit(tmp_path):
    from trex.campaign_entry import Launch, write_launch_scripts
    # The production script's ordering is the boundary that failed-startup
    # accounting depends on; the post-drain script does not acquire this entry.
    run = tmp_path / "run"
    run.mkdir()
    launch = Launch(("0", "1", "2", "3"), 12., 48., 10, 0, 4, 16, "fixture", "gpu", "a100")
    write_launch_scripts(run, launch, python="/fixture/python", foldseek="/fixture/foldseek",
                         dry_run=True, allocation_cutoff=True)
    script = (run / "launch.sbatch").read_text()
    marker = '-m trex.execution.allocation_entry --archive-root "$RUN/archive"'
    assert marker in script
    assert script.index(marker) < script.index('source "$RUN/runtime.env"')
    assert script.index(marker) < script.index("trex.cli verify-run")
    assert script.index(marker) < script.index('-m trex.cli design')
    assert "\nsbatch " not in script
    assert marker not in (run / "post_drain.sbatch").read_text()
