"""The ledger is the one source of a generation lease.

Watchers and worker supervision read the committed lease from the ledger file itself, without the
ledger lock: writers replace the file atomically under the exclusive lock, so a read sees one
committed revision and never waits for a transaction. No per-lease copies are written. The
views are shared by every reader of the process: a commit of the process stores its own
views, the file is parsed only after another process's commit, and an older revision never
replaces a newer one. If a read fails the newest good view stays in force; with none the error
propagates and the watcher stops its worker. Real ledger, flock, resource watcher and a CPU
sleep standing in for a GPU worker.
"""
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.execution import campaign_runtime as runtime
from trex.execution import resource_watch
from trex.execution import tranches as ledger_module
from trex.execution.control_actions import apply_actions
from trex.execution.ledger_store import Store
from trex.execution.tranches import TrancheLedger
from trex.identity import exclusive_lock
from trex.tests.fixtures.campaign_control import action, built, campaign, launch  # noqa: F401 - pytest fixture
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - pytest fixture (campaign uses it)

EIO = (5, "Input/output error")


def _process(ledger):
    """``ledger`` as another process holds it: its own committed state and lease views."""
    ledger.store = Store(ledger.path)
    return ledger
OLDER_READER = "older-reader"


class _LedgerOpen:
    """Path.open of the ledger file: slowed in the thread OLDER_READER (it opened an older revision
    and reads it slowly), and EIO for everyone while ``fault`` is on."""

    def __init__(self, monkeypatch, path):
        self.path, self.fault = path, False
        self.entered, self.release = threading.Event(), threading.Event()
        real = Path.open
        outer = self

        class Slow:
            def __init__(self, handle):
                self.handle = handle

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.handle.close()

            def fileno(self):
                return self.handle.fileno()

            def read(self, *args):
                outer.entered.set()
                assert outer.release.wait(10)
                return self.handle.read(*args)

        def opened(path, *args, **kwargs):
            if path == outer.path and outer.fault:
                raise OSError(*EIO)
            handle = real(path, *args, **kwargs)
            if path == outer.path and threading.current_thread().name == OLDER_READER:
                return Slow(handle)
            return handle
        monkeypatch.setattr(Path, "open", opened)


def _older_read_finishing_late(tmp_path, monkeypatch, *, writer_process, update):
    """Another worker's watcher reads revision R slowly while ``update`` commits R+1 and this
    process reads R+1; then the older read finishes. Returns (reader, the R+1 view read, the open)."""
    setup = make_ledger(tmp_path)
    reserve(setup, "g", native_cap_gpu_h=3 / 3600)
    reserve(setup, "h")
    reader = _process(TrancheLedger(tmp_path))  # one process's shared reader, at its first reads
    writer = reader if writer_process == "same" else setup
    ledger_open = _LedgerOpen(monkeypatch, reader.path)
    errors = []

    def older_read():
        try:
            reader.lease("h")
        except Exception as exc:  # asserted below: there is none
            errors.append(exc)
    older = threading.Thread(target=older_read, name=OLDER_READER)
    older.start()
    assert ledger_open.entered.wait(10)
    writer._mutate("change", {}, lambda s: s["batches"]["g"].update(update))
    observed = reader.lease("g")
    ledger_open.release.set()
    older.join(10)
    assert not older.is_alive() and errors == []
    return reader, observed, ledger_open


def _watch(ledger, tmp_path, *, cap_s, hold_lock):
    """Run the real watcher on a sleeping process; optionally while another holder keeps the lock."""
    adapter = SimpleNamespace(ledger=ledger, archive=SimpleNamespace(root=tmp_path), config={})
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    slot = SimpleNamespace(proc=proc, cand=SimpleNamespace(candidate_id="g", config_delta={}),
                           launched_at=time.time(), tick_id="t", out_dir=tmp_path / "w", slot_id=0)
    try:
        if hold_lock:
            with exclusive_lock(ledger.lock):  # another transaction doing slow disk I/O
                resource_watch.start(adapter, slot)
                proc._trex_resource_watch.join(timeout=cap_s + 1)
                running_after_cap = proc.poll() is None
        else:
            resource_watch.start(adapter, slot)
            proc._trex_resource_watch.join(timeout=cap_s + 1)
            running_after_cap = proc.poll() is None
        proc._trex_resource_watch.join(timeout=10)
        return running_after_cap, resource_watch.completed_observation(adapter, slot)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


@pytest.mark.parametrize("hold_lock", [False, True])
def test_a_committed_stop_reaches_the_watcher_without_the_ledger_lock(tmp_path, hold_lock):
    """A committed stop while another transaction holds the lock.

    The watcher does not wait for the lock past its 3 s cap."""
    ledger = make_ledger(tmp_path)
    reserve(ledger, native_cap_gpu_h=3 / 3600)
    ledger._mutate("stop", {}, lambda s: s["batches"]["g"].update(stop_requested=True))
    running_after_cap, marker = _watch(TrancheLedger(tmp_path), tmp_path, cap_s=3.0, hold_lock=hold_lock)
    assert not running_after_cap
    assert marker["termination_reason"] == resource_watch.SCIENTIFIC_STOP
    assert marker["ended_at"] - marker["started_at"] < 1.0  # the stop, not the cap


def test_the_watcher_keeps_its_cap_while_another_transaction_holds_the_lock(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger, native_cap_gpu_h=3 / 3600)
    running_after_cap, marker = _watch(TrancheLedger(tmp_path), tmp_path, cap_s=3.0, hold_lock=True)
    assert not running_after_cap
    assert marker["termination_reason"] == resource_watch.RESOURCE_LEASE_EXPIRED
    assert marker["ended_at"] - marker["started_at"] <= 3.0


@pytest.mark.slow
def test_an_extension_committed_while_a_worker_runs_reaches_its_watcher(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger, native_cap_gpu_h=2 / 3600)
    reader = TrancheLedger(tmp_path)  # the watcher's process-wide reader
    adapter = SimpleNamespace(ledger=reader, archive=SimpleNamespace(root=tmp_path), config={})
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    slot = SimpleNamespace(proc=proc, cand=SimpleNamespace(candidate_id="g", config_delta={}),
                           launched_at=time.time(), tick_id="t", out_dir=tmp_path / "w", slot_id=0)
    try:
        resource_watch.start(adapter, slot)
        ledger._mutate("extend", {}, lambda s: s["batches"]["g"].update(cap_gpu_h=20 / 3600, lease_revision=2))
        time.sleep(3.0)
        assert proc.poll() is None  # past the original 2 s cap (killed at 1 s with its slack): the extension was read
        ledger._mutate("stop", {}, lambda s: s["batches"]["g"].update(stop_requested=True))
        proc._trex_resource_watch.join(timeout=5)
        marker = resource_watch.completed_observation(adapter, slot)
        assert marker["termination_reason"] == resource_watch.SCIENTIFIC_STOP
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def test_no_per_lease_copies_are_written(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger._mutate("extend", {}, lambda s: s["batches"]["g"].update(cap_gpu_h=.2, lease_revision=2))
    ledger._mutate("stop", {}, lambda s: s["batches"]["g"].update(stop_requested=True))
    assert ledger.lease("g")["cap_gpu_h"] == .2 and ledger.lease("g")["stop_requested"]
    assert not (tmp_path / "tranche_leases").exists()
    assert "leases" not in ledger.read()["storage"]


def test_the_ledger_is_parsed_once_per_committed_change_for_every_reader(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    reserve(ledger, "h")
    reader = _process(TrancheLedger(tmp_path))
    parses = []
    real = json.loads
    def parsed_ledger(raw, *a, **k):
        value = real(raw, *a, **k)
        if isinstance(value, dict) and value.get("schema") == ledger_module.LEDGER_SCHEMA:
            parses.append(1)
        return value
    monkeypatch.setattr(ledger_module.json, "loads", parsed_ledger)
    for _ in range(50):  # watcher polls of two launches with no change
        reader.lease("g")
        reader.lease("h")
    assert len(parses) == 1
    monkeypatch.undo()
    ledger._mutate("stop", {}, lambda s: s["batches"]["g"].update(stop_requested=True))
    monkeypatch.setattr(ledger_module.json, "loads", parsed_ledger)
    assert reader.lease("g")["stop_requested"] and not reader.lease("h")["stop_requested"]
    assert len(parses) == 2  # one parse for the new revision, shared by both launches


def test_a_failed_read_keeps_the_last_good_view(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    reserve(ledger, native_cap_gpu_h=.1)
    reader = _process(TrancheLedger(tmp_path))
    assert reader.lease("g")["cap_gpu_h"] == .1  # a good view
    ledger._mutate("extend", {}, lambda s: s["batches"]["g"].update(cap_gpu_h=.2, lease_revision=2))
    real = Path.open
    def failing_open(self, *args, **kwargs):
        if self == ledger.path:
            raise OSError(*EIO)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", failing_open)
    assert reader.lease("g")["cap_gpu_h"] == .1  # the last good cap stays enforced
    monkeypatch.undo()
    assert reader.lease("g")["cap_gpu_h"] == .2  # the extension arrives once a read succeeds


def test_without_a_good_view_the_error_propagates_and_the_watcher_stops_its_worker(tmp_path, monkeypatch):
    make_ledger(tmp_path)
    reader = TrancheLedger(tmp_path)
    real = Path.open
    def failing_open(self, *args, **kwargs):
        if self == reader.path:
            raise OSError(*EIO)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(OSError):
        reader.lease("g")
    adapter = SimpleNamespace(ledger=reader, archive=SimpleNamespace(root=tmp_path), config={})
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    slot = SimpleNamespace(proc=proc, cand=SimpleNamespace(candidate_id="g", config_delta={}),
                           launched_at=time.time(), tick_id="t", out_dir=tmp_path / "w", slot_id=0)
    try:
        resource_watch.start(adapter, slot)
        proc._trex_resource_watch.join(timeout=10)
        monkeypatch.undo()
        marker = resource_watch.completed_observation(adapter, slot)
        assert proc.poll() is not None and marker["termination_reason"] == "resource_watch_unavailable"
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def test_an_unknown_batch_has_no_lease(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    with pytest.raises(ValueError, match="No lease for batch"):
        ledger.lease("absent")


def test_concurrent_readers_never_wait_for_the_ledger_lock(tmp_path):
    """Many threads read while the lock is held for a long time: every read returns at once."""
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    reader = TrancheLedger(tmp_path)
    durations = []
    def poll():
        start = time.perf_counter()
        for _ in range(20):
            reader.lease("g")
        durations.append(time.perf_counter() - start)
    with exclusive_lock(ledger.lock):
        threads = [threading.Thread(target=poll) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
    assert len(durations) == 4 and max(durations) < 2.0


# ---------------------------------------------------------------- an older read finishing late never rolls the views back

@pytest.mark.parametrize("change", ["extend", "stop"])
@pytest.mark.parametrize("writer_process", ["same", "other"])
def test_an_older_read_finishing_late_never_replaces_a_newer_view(tmp_path, monkeypatch, change, writer_process):
    """The older revision does not replace the views, so a failed read neither falls back to the old
    cap nor loses the stop the process had already read."""
    update = {"cap_gpu_h": 20 / 3600, "lease_revision": 2} if change == "extend" else {"stop_requested": True}
    reader, observed, ledger_open = _older_read_finishing_late(tmp_path, monkeypatch, writer_process=writer_process,
                                                               update=update)
    assert {k: observed[k] for k in update} == update
    ledger_open.fault = True
    assert reader.lease("g") == observed  # every read fails now: the newest good view


@pytest.mark.slow
def test_the_watcher_keeps_an_extension_it_read_when_an_older_read_finishes_late(tmp_path, monkeypatch):
    """Watcher arm: the worker is not killed at the superseded 3 s cap."""
    reader, observed, ledger_open = _older_read_finishing_late(
        tmp_path, monkeypatch, writer_process="other", update={"cap_gpu_h": 20 / 3600, "lease_revision": 2})
    assert observed["cap_gpu_h"] == 20 / 3600
    ledger_open.fault = True
    adapter = SimpleNamespace(ledger=reader, archive=SimpleNamespace(root=tmp_path), config={})
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    slot = SimpleNamespace(proc=proc, cand=SimpleNamespace(candidate_id="g", config_delta={}),
                           launched_at=time.time(), tick_id="t", out_dir=tmp_path / "w", slot_id=0)
    try:
        resource_watch.start(adapter, slot)
        proc._trex_resource_watch.join(timeout=4)
        assert proc.poll() is None  # alive past the superseded cap: the 20 s view stays enforced
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        proc._trex_resource_watch.join(timeout=5)


def test_a_commit_of_this_process_costs_its_readers_no_parse(tmp_path, monkeypatch):
    """The committing process stores the views of the bytes it wrote under that file's identity; only
    another process's commit (an operator command) is parsed, once."""
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    other = _process(TrancheLedger(tmp_path))
    ledger._mutate("extend", {}, lambda s: s["batches"]["g"].update(cap_gpu_h=.2, lease_revision=2))
    assert ledger.store.lease_cache[0] == ledger.store.files_key()
    parses, real = [], json.loads
    def parsed_ledger(raw, *a, **k):
        value = real(raw, *a, **k)
        if isinstance(value, dict) and value.get("schema") == ledger_module.LEDGER_SCHEMA:
            parses.append(1)
        return value
    monkeypatch.setattr(ledger_module.json, "loads", parsed_ledger)
    assert ledger.lease("g")["cap_gpu_h"] == .2 and parses == []
    monkeypatch.undo()
    other._mutate("stop", {}, lambda s: s["batches"]["g"].update(stop_requested=True))
    monkeypatch.setattr(ledger_module.json, "loads", parsed_ledger)
    assert ledger.lease("g")["stop_requested"] and ledger.lease("g")["cap_gpu_h"] == .2
    assert len(parses) == 1


@pytest.mark.parametrize("verb", ["extend", "stop"])
@pytest.mark.parametrize("fail_after_commit", [False, True])
def test_a_committed_control_action_reaches_the_watchers_lease(campaign, monkeypatch, verb, fail_after_commit):
    """A real LLM control action (and its retry after an EIO once the ledger was replaced) reaches the
    lease the watchers read, in this process and in a fresh one."""
    adapter, evidence = campaign
    _, candidate = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate],
                  decision_id="start", selected_launches=[launch(candidate)])
    context = runtime.project(adapter, evidence)
    proposal = action(replace(evidence, task_context=context), candidate, verb=verb, kind="batch")
    before = adapter.ledger.read()["batches"][candidate.candidate_id]
    if verb == "extend":
        proposal["resource_increment"]["lease_expires_at"] = before["lease_expires_at"] + 300
    real_write = ledger_module._durable_write
    fault = {"on": fail_after_commit}

    def write(path, text):
        identity = real_write(path, text)
        if path == adapter.ledger.path and fault["on"]:
            fault["on"] = False
            raise OSError(*EIO)  # after os.replace: the directory fsync failed
        return identity
    monkeypatch.setattr(ledger_module, "_durable_write", write)
    try:
        apply_actions(adapter, context, [proposal], [], decision_id="control")
    except OSError:
        assert fail_after_commit
    committed = adapter.ledger.read()
    apply_actions(adapter, context, [proposal], [], decision_id="control")
    replayed = adapter.ledger.read()
    assert replayed["revision"] == committed["revision"] and replayed["spent_gpu_h"] == committed["spent_gpu_h"]
    expected = replayed["batches"][candidate.candidate_id]
    # The action took effect (equality alone would also pass a rejected action).
    if verb == "stop":
        assert expected["stop_requested"] and not before.get("stop_requested")
    else:
        assert expected["lease_expires_at"] == before["lease_expires_at"] + 300
    for reader in (adapter.ledger, TrancheLedger(adapter.archive.root)):
        lease = reader.lease(candidate.candidate_id)
        assert lease["cap_gpu_h"] == expected["cap_gpu_h"]
        assert lease["lease_expires_at"] == expected["lease_expires_at"]
        assert lease["stop_requested"] == bool(expected.get("stop_requested"))
