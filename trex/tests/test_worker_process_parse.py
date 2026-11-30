"""Old and new started records preserve later parse-failure attribution."""
from copy import deepcopy
from trex.dispatch_outcomes import dispatch_mode, unambiguous_launch_index
import pytest
from trex import controller
from trex.record_reconstruction import _reconstruct
from trex.schemas import DispatchRecord, LaunchDecision, WorkerProcessIdentity, to_jsonable
from trex.tests.fixtures.dispatch_attempt_writers import _parse_fixture, _parse_failures


IDENTITY = {"pid":4321,"start_ticks":987654,"host":"nodeA","slurm_job_id":"100"}



def _new(identity):
    return to_jsonable(DispatchRecord('D1','T1','C1','started',worker_process=WorkerProcessIdentity(**identity)))

def test_reopened_start_preserves_attempt_and_exact_selection_for_parse_failure(tmp_path):
    archive,slot,started=_parse_fixture(tmp_path,kind='exact',attempt=3,archive_start=False)
    raw=to_jsonable(started)
    raw['worker_process']={'pid':None,'start_ticks':None,'host':'nodeA','slurm_job_id':'100'}
    archive.append(_reconstruct(DispatchRecord,raw))
    slot.dispatch_record=list(archive.iter_records(DispatchRecord))[0]
    before=(archive.root/'dispatch_records.jsonl').read_bytes()
    controller._append_parse_failed_dispatch_record(archive,slot,'fixture parser failure')
    [failed]=_parse_failures(archive)
    assert failed.attempt==3 and failed.launch_id==started.launch_id
    assert dispatch_mode(failed,unambiguous_launch_index(archive.iter_records(LaunchDecision)))=='explore'
    assert (archive.root/'dispatch_records.jsonl').read_bytes().startswith(before)


def test_capture_preserves_known_pid_when_birth_lookup_alone_fails(monkeypatch):
    import importlib.util
    from types import SimpleNamespace
    assert importlib.util.find_spec("trex.worker_process") is not None
    from trex import worker_process
    monkeypatch.setattr(worker_process.socket, "gethostname", lambda: "nodeA")
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    def missing_ticks(pid):
        assert pid == 4321
        raise OSError("synthetic unavailable birth ticks")
    identity, reason = worker_process.capture(SimpleNamespace(pid=4321), process_start_ticks=missing_ticks)
    assert to_jsonable(identity) == {"pid":4321,"start_ticks":None,"host":"nodeA","slurm_job_id":"100"}
    assert "synthetic unavailable birth ticks" in reason


def _load_script(name):
    import importlib.util
    from pathlib import Path
    import trex
    path = Path(trex.__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location("process_probe_" + path.stem, path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("same_birth", [False, True], ids=["reused-PID", "live-original"])
def test_operator_absence_reader_uses_exact_current_process_identity(same_birth):
    import os,socket
    operator = _load_script("tranche_operator.py")
    ticks = controller._pid_start_ticks(os.getpid())
    assert ticks is not None
    birth = ticks if same_birth else ticks+1
    row = _new({"pid":os.getpid(),"start_ticks":birth,"host":socket.gethostname(),"slurm_job_id":None})
    record = _reconstruct(DispatchRecord,row)
    if same_birth:
        with pytest.raises(SystemExit,match="still alive"):
            operator.fenced_dispatch_absent(record,None)
    else:
        assert operator.fenced_dispatch_absent(record,None) == "same_node_proc_absent"
