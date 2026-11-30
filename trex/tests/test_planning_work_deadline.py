"""Planning CPU work stops at the existing deadline; readout remains independent."""
import json
import os
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.controller import _DecisionRunner
from trex.execution import campaign_runtime, cutoff
from trex.execution.deadline import PlanningDeadlineReached
from trex.foldseek_clusterer import cluster_structure_files
from trex.tests.fixtures.history_ownership_and_verified_parent_inputs import _measured_case
from trex.tests.fixtures.campaign_control import campaign  # noqa: F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401
from trex.tests.fixtures.tranche_loop_async import harness, _finish  # noqa: F401


@pytest.mark.parametrize("victim_kind", ["source", "reference", "same_path"])
def test_parent_replacement_between_check_and_freeze_is_rejected(bridge, tmp_path, monkeypatch, victim_kind):
    adapter, row, _, _, source, reference = _measured_case(
        bridge, tmp_path, same_reference=victim_kind == "same_path")
    victim = reference if victim_kind == "reference" else source
    original = adapter._freeze
    changed = False

    def freeze(path):
        nonlocal changed
        if Path(path) == victim and not changed:
            lines = victim.read_text().splitlines(True)
            index = next(i for i, line in enumerate(lines) if line.startswith("ATOM"))
            line = lines[index]
            lines[index] = line[:30] + f"{float(line[30:38]) + 1.:8.3f}" + line[38:]
            victim.write_text("".join(lines))
            changed = True
        return original(path)

    monkeypatch.setattr(adapter, "_freeze", freeze)
    with pytest.raises(ValueError, match="Measured design input/reference changed"):
        campaign_runtime.parent_geometry(adapter, row)
    assert changed


def binary(tmp_path, *, slow=False):
    path = tmp_path / ("slow-foldseek" if slow else "fixture-foldseek")
    if slow:
        program = (
            "import json, os, time\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    time.sleep(30)\n"
            "    os._exit(0)\n"
            f"open({str(tmp_path / 'processes.json')!r}, 'w').write(json.dumps([os.getpid(), pid]))\n"
            "os.waitpid(pid, 0)\n"
        )
    else:
        program = (
            "import pathlib, sys\n"
            "inputs=sorted(pathlib.Path(sys.argv[2]).glob('*.pdb'))\n"
            "pathlib.Path(sys.argv[3] + '_cluster.tsv').write_text("
            "''.join(p.stem + '\\t' + p.stem + '\\n' for p in inputs))\n"
        )
    path.write_text(f"#!{sys.executable}\n" + program)
    path.chmod(0o755)
    return path


def structures(bridge):
    source = bridge[2]
    return {"a": (source, "B"), "b": (source, "B")}


def start(call):
    runner = _DecisionRunner(asynchronous=True)
    runner.start({"kind": "planning", "tick_id": "deadline-fixture"}, call)
    return runner


def collect(runner):
    runner._thread.join(5)
    assert not runner._thread.is_alive(), "planning did not release the decision owner"
    return runner.collect()


@pytest.mark.parametrize("through_root_map", [False, True])
def test_preprocessing_stops_without_turning_deadline_into_unknown(bridge, tmp_path, monkeypatch, through_root_map):
    from trex import foldseek_clusterer, structural_roots
    real = foldseek_clusterer._write_chain_only_pdb
    calls = []
    def extract(*args, **kwargs):
        calls.append(str(args[0]))
        result = real(*args, **kwargs)
        monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
        return result
    monkeypatch.setattr(foldseek_clusterer, "_write_chain_only_pdb", extract)
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() + 60))
    tool = binary(tmp_path)
    def cluster():
        return cluster_structure_files(structures(bridge), target_id="fixture", foldseek_binary=str(tool))
    monkeypatch.setattr(structural_roots, "adapter_root_clusters", lambda _: cluster())
    runner = start((lambda: campaign_runtime._root_map(None)) if through_root_map else cluster)
    _, result, error = collect(runner)
    assert isinstance(error, PlanningDeadlineReached), (result, error)
    assert len(calls) == 1, "no second structure after the deadline"


def wait_for_processes(tmp_path):
    path = tmp_path / "processes.json"
    until = time.monotonic() + 8
    while time.monotonic() < until:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            time.sleep(.02)
    raise AssertionError("subprocess did not start")


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


def cleanup(pids, runner):
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if runner._thread is not None:
        runner._thread.join(5)


@pytest.mark.parametrize("expiry", ["operator_stop", "wall_deadline"])
def test_changed_deadline_reaps_foldseek_and_descendant_then_closes_cutoff(
        harness, campaign, bridge, tmp_path, monkeypatch, expiry):
    from trex.clustering_cache import cluster_structures_cached, _FOLDSEEK_CACHE
    adapter, _ = campaign
    loop = harness.make("async")
    loop.archive, loop.target, loop.tranches = adapter.archive, adapter.target, adapter
    (adapter.archive.root.parent / "controller_config.json").write_text(
        json.dumps({"completion_policy": cutoff.POLICY}))
    before = adapter.ledger.read()
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() + 60))
    tool = binary(tmp_path, slow=True)
    _FOLDSEEK_CACHE.clear()
    loop.runner.start({"kind": "planning", "tick_id": "long-root"}, lambda:
        cluster_structures_cached(structures(bridge), target_id="fixture", pool_scope="deadline-test",
                                  foldseek_binary=str(tool), timeout_seconds=60))
    pids = []
    try:
        pids = wait_for_processes(tmp_path)
        monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH",
                           str(time.time() + (.25 if expiry == "wall_deadline" else -1)))
        began = time.monotonic()
        receipt = loop.close_allocation(deadline=time.time() + 20 * len(loop.pool) + 5, reason="deadline_test")
        assert receipt["status"] == "closed"
        assert receipt["unresolved_decision"] is None
        assert time.monotonic() - began < 4
        assert all(not alive(pid) for pid in pids)
        assert not _FOLDSEEK_CACHE, "aborted clustering cannot become a cached result"
        after = adapter.ledger.read()
        for field in ("spent_gpu_h", "obligations"):
            assert after[field] == before[field]
        assert adapter.ledger.summary(state=after)["reserved_gpu_h"] == adapter.ledger.summary(state=before)["reserved_gpu_h"]
        assert cutoff.read(adapter.archive.root) == receipt
        errors = (adapter.archive.root / "controller_errors.jsonl").read_text()
        assert "PlanningDeadlineReached" in errors
    finally:
        cleanup(pids, loop.runner)


def test_readout_is_not_cancelled_and_completed_receipts_are_unchanged(bridge, tmp_path, monkeypatch):
    tool = binary(tmp_path)
    options = dict(target_id="fixture", foldseek_binary=str(tool))
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
    # CPU readout shares clustering, but does not own a planning decision.
    reference = cluster_structure_files(structures(bridge), **options)
    assert reference.status == "ok"
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() + 60))
    _, result, error = collect(start(lambda: cluster_structure_files(structures(bridge), **options)))
    assert error is None
    assert asdict(result) == asdict(reference)


def test_expired_decision_does_not_start_work(monkeypatch):
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
    started = []
    _, _, error = collect(start(lambda: started.append(True)))
    assert isinstance(error, PlanningDeadlineReached)
    assert not started


def test_readout_is_independent_of_another_active_decision(bridge, tmp_path, monkeypatch):
    import threading
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() + 60))
    def decision():
        entered.set()
        assert release.wait(8)
    runner = start(decision)
    assert entered.wait(2)
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
    try:
        result = cluster_structure_files(structures(bridge), target_id="fixture",
                                        foldseek_binary=str(binary(tmp_path)))
        assert result.status == "ok"
    finally:
        release.set()
    _, _, error = collect(runner)
    assert isinstance(error, PlanningDeadlineReached)


def test_failed_synchronous_decision_releases_its_scope(monkeypatch):
    from trex.execution.deadline import check_planning_work
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
    runner = _DecisionRunner(asynchronous=False)
    runner.start({"tick_id": "sync-stop"}, lambda: None)
    _, _, error = runner.collect()
    assert isinstance(error, PlanningDeadlineReached)
    check_planning_work()  # The same thread can now perform ordinary CPU readout.
