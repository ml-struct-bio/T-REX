"""An unreadable process record is not proof that a Proton preparation wrapper ended.

Only evidence settles a wrapper (an exit seen by our handle, no /proc entry, a zombie,
a reused pid or another boot); an unverifiable one keeps its reservation, is never
signalled, and leaves the cutoff unresolved instead of falsely closed. The cutoff case
uses a real wrapper, a fake CPU runner, a restart without the local handle and an injected
/proc I/O error.
"""
import errno
import os
import signal
import subprocess
import sys
from functools import partial
import time
from pathlib import Path

import pytest

from trex.execution import cutoff
from trex.proton import preparation
from trex.tests.fixtures.proton_lane_failure_boundaries import admit_parents, build_trimer, lane_available, proton_python


def _launched_then_restarted(tmp_path, monkeypatch):
    adapter, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(adapter, target, binder, tmp_path, ["parent"])
    proton_python(adapter, tmp_path, behavior={"mode": "sleep", "seconds": 50})
    lane_available(monkeypatch)
    adapter.config["completion_policy"] = cutoff.POLICY
    launched = preparation.service(adapter)
    assert launched["status"] == "launched", launched
    job_id = launched["job_id"]
    proc = preparation._PROCS[job_id]
    directory = preparation._jobs_root(adapter) / job_id
    until = time.monotonic() + 20
    while not (directory / "started.json").exists() and time.monotonic() < until:
        time.sleep(.05)
    assert (directory / "started.json").exists() and proc.poll() is None
    preparation._PROCS.pop(job_id)  # a restarted controller has no local handle
    return adapter, job_id, proc


def _unreadable(monkeypatch, pid):
    read_text = Path.read_text

    def faulted(path, *args, **kwargs):
        if str(path) == f"/proc/{pid}/stat":
            raise OSError(errno.EIO, "injected process metadata I/O failure")
        return read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", faulted)
    return lambda: monkeypatch.setattr(Path, "read_text", read_text)


def _charge(adapter, job_id):
    return adapter.ledger.read()["ph_auxiliary_costs"]["center_preparation:" + job_id]["status"]


def _entry(adapter, job_id):
    return next(e for e in preparation._load_jobs(adapter) if e["job"]["job_id"] == job_id)


def _stop(proc, job_id):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    preparation._PROCS.pop(job_id, None)


@pytest.mark.parametrize("proc_io_error", [False, True], ids=["readable", "unreadable"])
def test_unverifiable_wrapper_keeps_the_cutoff_unresolved(tmp_path, monkeypatch, proc_io_error):
    adapter, job_id, proc = _launched_then_restarted(tmp_path, monkeypatch)
    try:
        if proc_io_error:
            _unreadable(monkeypatch, proc.pid)
        shutdown = preparation.shutdown(adapter, deadline=time.time() + 10)
        receipt = cutoff.close(adapter, deadline=time.time() + 60, reason="preparation_liveness")
        if proc_io_error:
            assert proc.poll() is None, "an unverifiable pid is never signalled"
            assert shutdown["errors"] == [{"job_id": job_id, "reason": "process_liveness_unverified"}]
            assert _charge(adapter, job_id) == "reserved" and receipt["status"] != "closed"
        else:
            assert shutdown["errors"] == [] and _charge(adapter, job_id) != "reserved"
            assert receipt["status"] == "closed"
    finally:
        _stop(proc, job_id)


def test_service_loop_settles_only_a_proven_exit(tmp_path, monkeypatch):
    adapter, job_id, proc = _launched_then_restarted(tmp_path, monkeypatch)
    later = time.time() + preparation.LAUNCH_GRACE_S + 1
    try:
        restore = _unreadable(monkeypatch, proc.pid)
        preparation._advance(adapter, _entry(adapter, job_id), later)
        assert _charge(adapter, job_id) == "reserved" and proc.poll() is None
        restore()
        _stop(proc, job_id)  # reaped: its /proc entry is gone, so the exit is proven
        preparation._advance(adapter, _entry(adapter, job_id), later)
        assert _charge(adapter, job_id) != "reserved"
    finally:
        _stop(proc, job_id)


def test_only_evidence_proves_an_exit(monkeypatch):
    own = preparation._process_identity(os.getpid())
    assert preparation._liveness(own) == "running"
    assert preparation._liveness(None) == "exited"
    assert preparation._liveness({**own, "start_ticks": own["start_ticks"] + 1}) == "exited"  # reused pid
    assert preparation._liveness({**own, "boot_id": "another-boot"}) == "exited"
    assert preparation._liveness({**own, "pid": 2 ** 22 + 12345}) == "exited"  # above pid_max: no /proc entry
    assert preparation._liveness({**own, "start_ticks": None}) == "unknown"
    assert preparation._liveness({**own, "boot_id": None}) == "unknown", "recorded identity incomplete"
    child = subprocess.Popen(["true"])
    try:
        record = preparation._process_identity(child.pid)
        until = time.monotonic() + 5
        while preparation._liveness(record) == "running" and time.monotonic() < until:
            time.sleep(.02)
        assert preparation._liveness(record) == "exited", "an exited, unreaped zombie is an exit"
    finally:
        child.wait(timeout=5)
    monkeypatch.setattr(preparation, "_boot_id", lambda: None)
    assert preparation._liveness(own) == "unknown", "a live pid without a readable boot is unconfirmed"
    # Proofs of exit do not need the boot id.
    assert preparation._liveness({**own, "pid": 2 ** 22 + 12345}) == "exited"
    assert preparation._liveness({**own, "start_ticks": own["start_ticks"] + 1}) == "exited"


@pytest.mark.slow
def test_backstop_settles_only_after_the_kill_took_effect(tmp_path, monkeypatch):
    """A failed SIGKILL does not settle a live wrapper."""
    adapter, job_id, proc = _launched_then_restarted(tmp_path, monkeypatch)
    entry = _entry(adapter, job_id)
    later = entry["state"]["launched_at"] + entry["job"]["timeout_s"] + preparation.KILL_GRACE_S + 1
    try:
        with monkeypatch.context() as patched:
            def denied(pid, sig):
                raise PermissionError(errno.EPERM, "injected failed process-group termination")
            patched.setattr(preparation.os, "killpg", denied)
            preparation._advance(adapter, entry, later)
        receipt = cutoff.close(adapter, deadline=later + 60, reason="failed_termination")
        state = _entry(adapter, job_id)["state"]
        assert proc.poll() is None and _charge(adapter, job_id) == "reserved" and receipt["status"] != "closed"
        assert "PermissionError" in state["termination_unconfirmed"]["kill_error"]
        preparation._advance(adapter, _entry(adapter, job_id), later)  # the kill now works
        assert proc.poll() is not None and _charge(adapter, job_id) != "reserved"
        assert _entry(adapter, job_id)["state"]["charged"]["measurement"] == "killed_by_controller_charged_reserved_cap"
    finally:
        _stop(proc, job_id)


def test_own_handle_is_stopped_when_the_identity_record_is_unreadable(tmp_path, monkeypatch):
    adapter, job_id, proc = _launched_then_restarted(tmp_path, monkeypatch)
    preparation._PROCS[job_id] = proc  # this controller still owns the wrapper
    started = preparation._jobs_root(adapter) / job_id / "started.json"
    read_text = Path.read_text

    def faulted(path, *args, **kwargs):
        if Path(path) == started:
            raise OSError(errno.EIO, "injected started.json read failure")
        return read_text(path, *args, **kwargs)
    try:
        monkeypatch.setattr(Path, "read_text", faulted)
        shutdown = preparation.shutdown(adapter, deadline=time.time() + 10)
        assert proc.poll() is not None, "our own wrapper is always stopped"
        assert shutdown["errors"] == [] and _charge(adapter, job_id) != "reserved"
    finally:
        _stop(proc, job_id)


def test_unverifiable_wrapper_is_visible_in_the_service_view(tmp_path, monkeypatch):
    adapter, job_id, proc = _launched_then_restarted(tmp_path, monkeypatch)
    try:
        _unreadable(monkeypatch, proc.pid)
        status = preparation.service(adapter)
        assert status["status"] == "job_running" and status["process_liveness"] == "unknown"
        view = preparation.status_view(adapter)
        assert [j["process_liveness"] for j in view["jobs"] if j["job_id"] == job_id] == ["unknown"]
    finally:
        _stop(proc, job_id)


@pytest.mark.parametrize("own_handle", [False, True], ids=["restart", "owned"])
@pytest.mark.parametrize("route", ["service", "shutdown"])
def test_wrapper_exit_keeps_its_live_runner_reserved(tmp_path, monkeypatch, own_handle, route):
    """A wrapper-only SIGKILL does not leave a live runner behind a closed cutoff.

    Use the common campaign budget. Service must keep the reservation; shutdown
    stops the owned group, and only a group without live writers permits settlement.
    """
    monkeypatch.setattr(sys.modules[__name__], "build_trimer", partial(build_trimer, proton={"limits": {
        "scope": "campaign", "gpu_h": 15., "cpu_core_h": 160., "total_cpu_core_h": 160.,
        "max_gpu_fraction": 1.}}))
    adapter, job_id, proc = _launched_then_restarted(tmp_path, monkeypatch)
    if own_handle:
        preparation._PROCS[job_id] = proc
    try:
        until = time.monotonic() + 10
        children = []
        while not children and time.monotonic() < until:
            children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()
            if not children:
                time.sleep(.02)
        assert children
        child = int(children[0])
        assert os.getpgid(child) == proc.pid
        os.kill(proc.pid, signal.SIGKILL)  # deliberately do not kill the group
        proc.wait(timeout=5)
        process = _entry(adapter, job_id)["state"]["process"]
        assert not preparation._exit_proven(proc if own_handle else None, process)
        if route == "service":
            preparation._advance(adapter, _entry(adapter, job_id), time.time())
            assert _charge(adapter, job_id) == "reserved"
        else:
            preparation.shutdown(adapter, deadline=time.time() + 2)
            try:
                state = Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()[0]
                assert state in {"Z", "X"}, "shutdown must stop the orphan runner"
            except FileNotFoundError:
                pass
        receipt = cutoff.close(adapter, deadline=time.time() + 60, reason="orphan_runner")
        assert (receipt["status"] == "closed") == preparation._exit_proven(None, process)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)
        preparation._PROCS.pop(job_id, None)



def test_unreadable_orphan_runner_keeps_its_reservation(tmp_path, monkeypatch):
    adapter, job_id, proc = _launched_then_restarted(tmp_path, monkeypatch)
    try:
        until = time.monotonic() + 10
        children = []
        while not children and time.monotonic() < until:
            children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()
            if not children:
                time.sleep(.02)
        assert children
        child = int(children[0])
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        restore = _unreadable(monkeypatch, child)
        shutdown = preparation.shutdown(adapter, deadline=time.time() + 1)
        assert shutdown["errors"][0]["reason"] == "process_liveness_unverified"
        assert _charge(adapter, job_id) == "reserved"
        assert cutoff.close(adapter, deadline=time.time() + 60, reason="unreadable_orphan")["status"] != "closed"
        restore()
        assert preparation._liveness(_entry(adapter, job_id)["state"]["process"]) == "running"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)
        preparation._PROCS.pop(job_id, None)
