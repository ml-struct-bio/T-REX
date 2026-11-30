"""Settlement, claim, watcher and drain boundaries under storage and process faults. CPU only.

- A transient read of a controller-owned frozen reference (ProteinMPNN parse, canonical-L
  verification) keeps settlement pending; it never seals the batch or consumes the L attempt.
- An unreadable prepared Foldseek pin is unknown, never reported as a run without a pin.
- A dispatch claim whose ledger replace landed before the directory fsync failed stands and its
  launch proceeds (a claim cannot be replayed).
- An unreadable ResultRecord row holds the worker instead of dropping its output (a restart
  refuses the same archive).
- A process group outliving its leader keeps the watcher's kill reason and end.
- The POST drain stops at a settlement integrity error and runs the resume's
  recover_auxiliary_attempts.
- The LLM-facing cost basis says that charged GPU-h include running workers.
"""
import errno
import json
import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import controller, final_su
from trex.af2_observation import file_sha256
from trex.execution import tranches as tranches_module
from trex.execution.worker_supervision import supervise_worker_slots
from trex.identity import StorageWriteError
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import campaign  # noqa: F401 - pytest fixture
from trex.tests.fixtures.target_frame_canonical_observation import saved_observation  # noqa: F401 - pytest fixture
from trex.tests.fixtures.final_su_denominator_and_integrity import _executable, _pin, _structure_run
from trex.tests.fixtures.controller_settlement_storage_retry import EIO, _claimed_L, _rows
from trex.tests.fixtures.controller_settlement_error_classification import _supervise
from trex.tests.fixtures.controller_settlement_write_failures import _finished, _native
from trex.tests.fixtures.tranche_controller import add_final, bridge  # noqa: F401 - pytest fixture
from trex.tests.fixtures.worker_supervision import _dependencies
from trex.tests.fixtures import fake_generator_plugin


def _live_dependencies():
    return _dependencies(parse_worker_output=controller._parse_and_archive_worker_output,
                         record_parse_failure=controller._append_parse_failed_dispatch_record)


def _eio_on_binary_read(monkeypatch, target):
    """EIO only for the controller's digest read (mode rb) of ``target`` while switched on."""
    original = Path.open
    fault = {"on": True}

    def open_(path, mode="r", *args, **kwargs):
        if fault["on"] and path == target and mode == "rb":
            raise OSError(errno.EIO, "injected frozen-reference digest EIO")
        return original(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, "open", open_)
    return fault


# ---------------------------------------------------------------- transient frozen-reference reads

def test_a_transient_frozen_reference_read_keeps_a_proteinmpnn_settlement_pending(bridge, tmp_path,
                                                                                    monkeypatch):
    """No parse failure, no sealed batch, and the worker is not freed with its design unstored."""
    adapter, generation, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    frozen = adapter._freeze(pdb)
    candidate = replace(generation, candidate_id="mpnn", method_family="proteinmpnn_redesign",
                        intent_contract={"frozen_metric_reference": {"path": str(frozen),
                                                                     "sha256": file_sha256(frozen)}})
    adapter.archive.append(candidate)
    adapter.reserve_candidates([candidate], request_id="mpnn-wave")
    out = tmp_path / "mpnn-out"
    slot = _finished(candidate, out)
    slot.parent_pdb_str, slot.target_chains_csv, slot.binder_chain = str(frozen), "A", "B"
    (out / "seqs").mkdir()
    (out / "seqs" / "design.fa").write_text(
        ">native\nWY\n>T=0.1, sample=1, score=1.234, global_score=1.456, seq_recovery=0.5\nHY\n")
    fault = _eio_on_binary_read(monkeypatch, frozen)
    report = supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                                    dependencies=_live_dependencies(), clock=lambda: 136.)
    batch = adapter.ledger.read()["batches"]["mpnn"]
    assert slot.busy and not batch["batch_sealed"] and report.parse_failures == 0
    fault["on"] = False
    supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                           dependencies=_live_dependencies(), clock=lambda: 3700.)
    batch = adapter.ledger.read()["batches"]["mpnn"]
    assert not slot.busy and batch["batch_sealed"] and len(batch["final_rows"]) == 1
    assert batch["charged_gpu_h"] == pytest.approx(.01)


def test_a_transient_frozen_reference_read_does_not_consume_a_canonical_l_attempt(bridge, saved_observation,
                                                                                   tmp_path, monkeypatch):
    """The attempt does not fail (io), no finish is recorded, and no new GPU attempt is queued."""
    adapter, action, oid, out = _claimed_L(bridge, tmp_path)
    frozen = adapter.frozen_parent(action)
    report = saved_observation
    report["resolved_evaluation_policy"] = adapter.evaluation_policy.document()
    report["execution_input"]["evaluation_policy_sha256"] = adapter.evaluation_policy.document()["sha256"]
    report["input_pdb"] = frozen["path"]
    report["execution_input"]["input_sha256"] = frozen["file_sha256"]
    report["execution_input"]["metric_reference_sha256"] = frozen["reference_sha256"]
    report["metric_audit"]["metric_reference_pdb"] = frozen["reference_path"]
    report["metric_audit"]["metric_reference_sha256"] = frozen["reference_sha256"]
    (out / "af2_refilter_result.json").write_text(json.dumps(report))
    (out / "af2_expected_protocol.json").write_text(json.dumps(report["scoring_protocol"]))
    (out / "af2_expected_input.json").write_text(json.dumps(report["execution_input"]))
    monkeypatch.setattr(adapter, "_verify_evaluator", lambda report: None)  # fixture evaluator identity only
    slot = _finished(action, out)
    slot.parent_pdb_str, slot.target_chains_csv, slot.binder_chain = frozen["path"], "A", "B"
    fault = _eio_on_binary_read(monkeypatch, Path(frozen["reference_path"]))
    supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                           dependencies=_live_dependencies(), clock=lambda: 136.)
    attempt = adapter.ledger.read()["obligations"][oid]["attempts"][-1]
    assert slot.busy and not attempt.get("finish_sha256")
    fault["on"] = False
    supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                           dependencies=_live_dependencies(), clock=lambda: 200.)
    observation = adapter.ledger.read()["obligations"][oid]
    assert not slot.busy and observation["status"] == "complete" and len(observation["attempts"]) == 1


# ---------------------------------------------------------------- unreadable Foldseek pin

@pytest.mark.parametrize("manifest", ["readable", "eio", "malformed", "legacy_absent", "legacy_no_foldseek_key"])
def test_an_unreadable_prepared_pin_is_unknown_not_a_legacy_run(tmp_path, monkeypatch, capsys, manifest):
    _structure_run(tmp_path)
    pinned = _executable(tmp_path / "prepared-foldseek", "#!/bin/sh\nexit 0\n")
    wrong = _executable(tmp_path / "other-foldseek", "#!/bin/sh\nexit 1\n")
    path = tmp_path / "runtime_executables.json"
    if manifest in {"readable", "eio"}:
        _pin(tmp_path, pinned)
    elif manifest == "malformed":
        path.write_text('{"executables": ')
    elif manifest == "legacy_no_foldseek_key":
        path.write_text(json.dumps({"executables": {"claude_binary": {"status": "bound"}}}))
    original = Path.read_text

    def read_text(p, *args, **kwargs):
        if manifest == "eio" and p == path:
            raise OSError(errno.EIO, "transient prepared manifest read error")
        return original(p, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read_text)
    code = final_su.main([str(tmp_path), "--foldseek", str(wrong)])
    out = json.loads(capsys.readouterr().out)
    if manifest.startswith("legacy"):
        assert out["status"] == "final" and out["su"] == 1 and code == 0
        assert out["foldseek_pin"]["status"] == "unverified_no_prepare_pin"
    else:
        assert out["status"] == "unknown" and out["su"] is None and code != 0
        expected = "differs_from_prepare_pin" if manifest == "readable" else "unreadable_prepare_pin"
        assert out["foldseek_pin"]["status"] == expected


# ---------------------------------------------------------------- landed claims

def _fault_after_replace(monkeypatch, ledger, predicate):
    """_durable_write replaces the ledger, then the directory fsync fails once (EIO) when predicate(state)."""
    real = tranches_module._durable_write
    disk = {"on": True, "hits": 0}

    def write(path, text):
        identity = real(path, text)
        if disk["on"] and Path(path) == ledger.path and predicate(json.loads(text)):
            disk["on"] = False
            disk["hits"] += 1
            raise OSError(*EIO)
        return identity
    monkeypatch.setattr(tranches_module, "_durable_write", write)
    return disk


def test_a_landed_evaluation_claim_stands_and_its_launch_proceeds(bridge, monkeypatch):
    """No StorageWriteError: the obligation is never left running with no process."""
    adapter, candidate, pdb = bridge
    add_final(bridge)
    adapter.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
    action = adapter.evaluation_candidates()[0]
    adapter.archive.append(action)
    oid = action.config_delta["tranche_obligation_id"]
    disk = _fault_after_replace(monkeypatch, adapter.ledger, lambda s: s["obligations"][oid]["status"] == "running")
    launched = []
    process = (SimpleNamespace(pid=os.getpid()),)  # stands for the launched worker process
    assert adapter.guarded_dispatch(action, lambda: launched.append(1) or process) is process
    assert disk["hits"] == 1 and launched == [1]
    assert adapter.ledger.read()["obligations"][oid]["status"] == "running"
    with pytest.raises(ValueError, match="not claimable"):  # the landed claim is the one claim
        adapter.ledger.claim_evaluation(oid, token="again")


def test_a_landed_generation_claim_stands_and_its_launch_proceeds(bridge, monkeypatch):
    """No StorageWriteError or "already claimed": the batch is never left claimed, unsealed and unreleased."""
    adapter, candidate, pdb = bridge
    disk = _fault_after_replace(monkeypatch, adapter.ledger,
                                lambda s: s["batches"]["g"]["dispatch_state"] == "claimed")
    launched = []
    process = (SimpleNamespace(pid=os.getpid()),)
    assert adapter.guarded_dispatch(candidate, lambda: launched.append(1) or process) is process
    assert disk["hits"] == 1 and launched == [1]
    assert adapter.ledger.read()["batches"]["g"]["dispatch_state"] == "claimed"


def test_a_commit_whose_replace_did_not_land_still_raises(bridge, monkeypatch):
    adapter, candidate, pdb = bridge
    real = tranches_module._durable_write

    def write(path, text):
        if Path(path) == adapter.ledger.path:
            raise OSError(*EIO)  # before os.replace: nothing landed
        return real(path, text)
    monkeypatch.setattr(tranches_module, "_durable_write", write)
    revision = adapter.ledger.read()["revision"]
    with pytest.raises(StorageWriteError):
        adapter.guarded_dispatch(candidate, lambda: 1)
    assert adapter.ledger.read()["revision"] == revision


# ---------------------------------------------------------------- unreadable result row

def test_an_unreadable_result_row_holds_the_worker_instead_of_dropping_its_output(bridge, tmp_path,
                                                                                  monkeypatch):
    """The batch is not sealed without finals, r1 is not lost, and no parse failure is recorded."""
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    with (adapter.archive.root / "result_records.jsonl").open("a") as handle:
        handle.write('{"result_id": "torn", "parent_ids": [\n')
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    slot = _finished(candidate, tmp_path / "out")
    report = _supervise(slot, adapter, 136.0)
    batch = adapter.ledger.read()["batches"]["g"]
    assert report.parse_failures == 0 and slot.busy and "Cannot reconcile worker cost" in slot.settlement_error
    assert not batch["batch_sealed"] and batch["final_rows"] == [] and "r1" not in _rows(adapter.archive)


# ---------------------------------------------------------------- watcher ending the process group

def test_a_watcher_still_ending_the_group_keeps_the_settlement_pending(bridge, tmp_path):
    """The parser does not settle without the kill reason when a 1 s join finds no marker yet."""
    from trex.execution.worker_accounting import SettlementPending
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    adapter.adaptive = True
    slot = _finished(candidate, tmp_path / "out")
    release = threading.Event()
    watcher = threading.Thread(target=release.wait, args=(30,), daemon=True)
    watcher.start()
    slot.proc._trex_resource_watch = watcher
    try:
        started = time.time()
        with pytest.raises(SettlementPending, match="process group still ending"):
            controller._parse_and_archive_worker_output(slot, return_code=0, archive=adapter.archive,
                                                        target=adapter.target, auto_chain_sequence=[0])
        assert time.time() - started < 5 and not adapter.ledger.read()["batches"]["g"]["batch_sealed"]
    finally:
        release.set()
        watcher.join(5)


# ---------------------------------------------------------------- POST drain and auxiliary recovery

def test_the_post_drain_stops_at_a_settlement_integrity_error_and_recovers_auxiliary_attempts(tmp_path,
                                                                                                  monkeypatch):
    """The drain does not poll a refused busy slot until its deadline (TimeoutError)."""
    from trex import campaign_entry as ce
    from trex.execution.worker_accounting import SettlementIntegrityError
    from trex.tests.fixtures import release_lifecycle_config as lifecycle
    run, calls = lifecycle._drain_fixture(tmp_path, monkeypatch)
    recovered = []
    monkeypatch.setattr(lifecycle._FakeAdapter, "recover_auxiliary_attempts",
                        lambda self: recovered.append(1) or {}, raising=False)
    passes = {"n": 0}

    def supervise(pool, **kwargs):
        passes["n"] += 1
        if passes["n"] > 5:  # the drain must not keep polling the refused worker to its deadline
            raise AssertionError("POST drain kept polling a worker the ledger refused to settle")
        for slot in pool:
            if slot.busy and passes["n"] == 2:
                slot.cand = SimpleNamespace(candidate_id="L-1")  # a running L attempt
                slot.settlement_error = "SettlementIntegrityError: fixture ledger refusal"
    monkeypatch.setattr(controller, "supervise_worker_slots", supervise)
    with pytest.raises(SettlementIntegrityError, match="fixture ledger refusal"):
        ce.drain(SimpleNamespace(run=run, worker_gpus="0", max_wall_h=1.))
    assert passes["n"] == 2 and recovered == [1]
    assert "fixture ledger refusal" in lifecycle._receipt(run)["error"]


# ---------------------------------------------------------------- LLM cost basis

def test_the_llm_cost_basis_says_it_includes_running_workers(campaign):
    from trex.execution import campaign_runtime as runtime
    adapter, evidence = campaign
    context = runtime.project(adapter, replace(evidence, task_context={}))
    basis = context["parent_supply"]["cost_denominator"]["basis"]
    assert "settled worker GPU-h" not in basis and "running workers" in basis


# ---------------------------------------------------------------- one-shot artifact reads and group-owned GPU slots

def _eio_once_inside(monkeypatch, target, function):
    """One EIO for the digest read (mode rb) of ``target`` made from inside ``function``; later reads succeed."""
    import inspect
    original = Path.open
    hits = []

    def open_(path, mode="r", *args, **kwargs):
        if not hits and path == target and mode == "rb":
            frame, names = inspect.currentframe(), set()
            while frame:
                names.add(frame.f_code.co_name)
                frame = frame.f_back
            if function in names:
                hits.append(1)
                raise OSError(errno.EIO, "one-shot artifact read EIO")
        return original(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, "open", open_)
    return hits


def test_a_one_shot_parser_artifact_read_error_does_not_end_the_canonical_l(bridge, saved_observation, tmp_path,
                                                                             monkeypatch):
    """The parser does not turn the EIO into an unverified row: the attempt does not finish failed
    and the obligation does not close incomplete (nontransient_no_retry)."""
    adapter, action, oid, out = _claimed_L(bridge, tmp_path)
    frozen = adapter.frozen_parent(action)
    report = saved_observation
    report["resolved_evaluation_policy"] = adapter.evaluation_policy.document()
    report["execution_input"]["evaluation_policy_sha256"] = adapter.evaluation_policy.document()["sha256"]
    report["input_pdb"] = frozen["path"]
    report["execution_input"]["input_sha256"] = frozen["file_sha256"]
    report["execution_input"]["metric_reference_sha256"] = frozen["reference_sha256"]
    report["metric_audit"]["metric_reference_pdb"] = frozen["reference_path"]
    report["metric_audit"]["metric_reference_sha256"] = frozen["reference_sha256"]
    (out / "af2_refilter_result.json").write_text(json.dumps(report))
    (out / "af2_expected_protocol.json").write_text(json.dumps(report["scoring_protocol"]))
    (out / "af2_expected_input.json").write_text(json.dumps(report["execution_input"]))
    monkeypatch.setattr(adapter, "_verify_evaluator", lambda report: None)  # fixture evaluator identity only
    slot = _finished(action, out)
    slot.parent_pdb_str, slot.target_chains_csv, slot.binder_chain = frozen["path"], "A", "B"
    hits = _eio_once_inside(monkeypatch, Path(frozen["reference_path"]), "parse_af2_refilter_output")
    for clock in (136., 200.):
        supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                               dependencies=_live_dependencies(), clock=lambda: clock)
    observation = adapter.ledger.read()["obligations"][oid]
    assert hits == [1] and not slot.busy
    assert observation["status"] == "complete" and len(observation["attempts"]) == 1


def test_a_transient_canary_artifact_read_keeps_the_canary_unsettled(bridge, saved_observation, tmp_path,
                                                                        monkeypatch):
    """A valid canary does not fail for good, and the evaluator does not stay degraded."""
    from trex.tests.fixtures.controller_settlement_storage_retry import _running_canary
    adapter, candidate, out = _running_canary(bridge, tmp_path)
    frozen = adapter.qualification_canary_input
    report = saved_observation
    report["input_pdb"] = frozen["path"]
    report["execution_input"]["input_sha256"] = frozen["file_sha256"]
    report["execution_input"]["metric_reference_sha256"] = frozen["reference_sha256"]
    report["metric_audit"]["metric_reference_pdb"] = frozen["reference_path"]
    report["metric_audit"]["metric_reference_sha256"] = frozen["reference_sha256"]
    (out / "af2_refilter_result.json").write_text(json.dumps(report))
    monkeypatch.setattr(adapter, "_verify_evaluator", lambda report: None)
    fault = _eio_on_binary_read(monkeypatch, Path(frozen["reference_path"]))
    slot = SimpleNamespace(cand=candidate, out_dir=out)
    with pytest.raises(StorageWriteError):
        adapter.settle(slot, cumulative_gpu_h=.002, final=True)
    assert adapter.finalized_worker_cost(candidate) is None
    fault["on"] = False
    adapter.settle(slot, cumulative_gpu_h=.002, final=True)
    assert adapter.ledger.read()["evaluator_health"] == "healthy"
    assert adapter.finalized_worker_cost(candidate) == pytest.approx(.002)


@pytest.mark.slow
@pytest.mark.parametrize("group_ended", [True, False])
def test_a_slot_keeps_its_gpu_while_its_watcher_ends_the_process_group(tmp_path, monkeypatch, group_ended):
    """The leader's exit does not free the GPU slot while a TERM-resistant member of its group still
    runs, so queued work cannot be dispatched onto it."""
    import os
    import signal
    import subprocess
    import sys
    from trex.backends import process_management
    from trex.campaign.runtime import WorkerSlot
    from trex.execution import resource_watch
    from trex.tests.fixtures.sequence_tranches import make_ledger, reserve
    monkeypatch.setattr(process_management, "SIGTERM_GRACE_S", 3.)
    monkeypatch.setattr(process_management, "SIGKILL_GRACE_S", 1.)
    monkeypatch.delenv("TREX_ALLOCATION_DEADLINE_EPOCH", raising=False)
    ledger = make_ledger(tmp_path)
    reserve(ledger, "g", native_cap_gpu_h=2 / 3600.)
    ready = tmp_path / "child_ready"
    child = ("import signal,time,pathlib; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             f"pathlib.Path({str(ready)!r}).write_text('ready'); time.sleep(30)")
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(30)"
    proc = subprocess.Popen([sys.executable, "-c", parent], start_new_session=True)
    adapter = SimpleNamespace(ledger=ledger, archive=SimpleNamespace(root=tmp_path), config={}, adaptive=True)
    slot = WorkerSlot(0, "0", proc=proc, cand=SimpleNamespace(candidate_id="g", config_delta={}),
                      out_dir=tmp_path / "out", launched_at=time.time(), tick_id="t")
    loop = SimpleNamespace(tranches=adapter, pool=[slot], unsettled=[])
    try:
        limit = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < limit:
            time.sleep(.01)
        assert ready.exists()
        resource_watch.start(adapter, slot)  # kills at the cap; the leader dies, the child ignores TERM
        proc.wait(timeout=5)
        watcher = proc._trex_resource_watch
        if group_ended:
            watcher.join(timeout=8)
        controller._TrancheLoop._detach_finished(loop)
        if group_ended:
            assert not slot.busy and len(loop.unsettled) == 1
        else:
            assert watcher.is_alive() and slot.busy and not loop.unsettled
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)
        watcher = getattr(proc, "_trex_resource_watch", None)
        if watcher:
            watcher.join(timeout=8)
