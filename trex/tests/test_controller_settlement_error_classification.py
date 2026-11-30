"""Storage errors are classified once at the settlement boundary.

CPU-only fixtures. One rule (``identity.transient_failure``, which
``validation`` re-exports): a transient OSError on controller-owned state is retried, never a
failure row, a sealed batch, an invalid final, an attempt failure or a freed worker; at
restart it fails closed. A missing path keeps its caller's "absent" meaning and a
PermissionError stays a failure.
"""
import itertools
import json
from dataclasses import replace
from pathlib import Path

import pytest

from trex import controller
from trex.archive import Archive
from trex.campaign.runtime import WorkerSlot
from trex.execution import tranches as tranches_module
from trex.execution.worker_accounting import SettlementPending, launch_key
from trex.execution.worker_receipts import observe_worker
from trex.execution.worker_supervision import drain_worker_slots, supervise_worker_slots
from trex.identity import StorageWriteError, digest
from trex.observations import ledger as observation_ledger
from trex.output_parsers.types import ParseError
from trex.schemas import DispatchRecord, ResultRecord
from trex.tests.fixtures.controller_settlement_storage_retry import (EIO, _claimed_L, _claimed_observation, _dispatch,
                                                         _fail_text_reads, _marker, _rows)
from trex.tests.fixtures.controller_settlement_write_failures import _finished, _native, _parse, _switch
from trex.tests.fixtures.tranche_controller import add_final, bridge, write_pdb  # noqa: F401 - pytest fixture
from trex.tests.fixtures.worker_supervision import FakeProcess, _dependencies
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

from trex.tests.fixtures.controller_settlement_error_classification import (  # noqa: F401
    ENOENT,
    _fail_path,
    _malformed,
    _live_dependencies,
    _supervise,
    _restart,
)


EACCES = (13, "Permission denied")


def _archived_gpu_h(archive):
    return sum(r.gpu_h for r in archive.iter_records(ResultRecord))


# ---------------------------------------------------------------- one classification rule

@pytest.mark.parametrize("error, transient", [
    ((5, "Input/output error"), True), ((116, "Stale file handle"), True), ((28, "No space left on device"), True),
    ((37, "No locks available"), True), ((36, "File name too long"), True),
    (ENOENT, False), ((20, "Not a directory"), False), ((21, "Is a directory"), False), (EACCES, False)])
def test_storage_write_and_read_unless_absent_share_the_one_rule(tmp_path, monkeypatch, error, transient):
    from trex import identity, validation
    from trex.execution.worker_accounting import read_unless_absent
    assert validation.transient_failure is identity.transient_failure  # one definition, reused
    exc = OSError(*error)  # OSError(errno, ...) builds the errno's subclass (FileNotFoundError, ...)
    assert identity.transient_failure(exc) is transient
    def fail():
        raise OSError(*error)
    with pytest.raises(OSError) as raised:
        with identity.storage_write("fixture"):
            fail()
    assert isinstance(raised.value, StorageWriteError) is transient  # only transient errors are converted
    if not transient:
        assert type(raised.value) is type(exc)  # propagates unchanged
    path = tmp_path / "file"
    path.write_text("x")
    _fail_path(monkeypatch, "read_bytes", path, error=error)
    with pytest.raises(OSError) as raised:
        read_unless_absent(path)
    assert isinstance(raised.value, StorageWriteError) is transient
    if not transient:
        assert type(raised.value) is type(exc)


def test_permission_denied_on_a_worker_structure_is_an_invalid_final_again(bridge, tmp_path, monkeypatch, fake_generator):
    """Permission denied (errno 13) is an invalid final, never retried forever."""
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    _fail_path(monkeypatch, "read_bytes", pdb, error=EACCES)
    _parse(_finished(candidate, tmp_path / "out"), adapter, .01)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and len(batch["invalid_finals"]) == 1 and batch["final_rows"] == []


def test_a_missing_target_structure_is_an_invalid_final_again(bridge):
    """_frozen_read: ENOENT on the target PDB means an invalid final."""
    adapter, candidate, _ = bridge
    add_final(bridge)
    adapter.target_pdb.unlink()
    adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and len(batch["invalid_finals"]) == 1


def test_a_missing_observation_receipt_is_a_failed_attempt_not_a_retry(bridge, tmp_path):
    """ingest.settle: a removed receipt is a failed attempt, not a retry."""
    from trex.af2_observation import file_sha256
    adapter, cand, oid, out = _claimed_observation(bridge, tmp_path)
    receipt = out / "receipt.json"
    receipt.write_text(json.dumps({"evaluation_keys": [digest("k")]}))
    adapter.archive.append(ResultRecord(
        "o1", [cand.candidate_id], "target_frame_test", cand.method_family,  {},   .001,
        "ok", {"observation_id": oid, "evaluation_status": "complete", "observation_native_output": "present"},
        {"observation_receipt": str(receipt), "observation_receipt_sha256": file_sha256(receipt)}))
    receipt.unlink()
    adapter.settle(_finished(cand, out), cumulative_gpu_h=.005, final=True)
    attempt = observation_ledger.records(adapter.ledger.read())[oid]["attempts"][0]
    assert attempt.get("finish_sha256") and attempt["status"] == "failed"
    assert attempt["charged_gpu_h"] == pytest.approx(.005)


def test_a_permission_error_archiving_a_complexa_copy_stays_a_parse_error(tmp_path, monkeypatch):
    from trex.output_parsers import complexa
    source = tmp_path / "native" / "design.pdb"
    source.parent.mkdir()
    source.write_text("ATOM\nEND\n")
    def denied(*_args):
        raise PermissionError(*EACCES)
    monkeypatch.setattr(complexa.shutil, "copyfileobj", denied)
    with pytest.raises(ParseError):  # not retried forever
        complexa._durable_structure(str(source), source.parent, "r1", str(tmp_path / "archive" / "complexa_artifacts"))


# ---------------------------------------------------------------- the completion marker's stat

def test_a_completion_marker_stat_error_is_pending_not_a_parse_failure(bridge, tmp_path, monkeypatch, fake_generator):
    """An EIO from Path.is_file on the marker is handled like the protected read: pending."""
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    adapter.adaptive = True
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    slot = _finished(candidate, tmp_path / "out")
    marker = _marker(adapter, slot, ended_at=118.0)
    stat, read = _fail_path(monkeypatch, "is_file", marker), _fail_text_reads(monkeypatch, marker)
    _supervise(slot, adapter, 136.0)
    assert slot.busy and _rows(adapter.archive) == []
    assert not adapter.ledger.read()["batches"]["g"]["batch_sealed"]
    stat["on"] = read["on"] = False
    _supervise(slot, adapter, 136.0)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not slot.busy and _rows(adapter.archive) == ["r1"] and batch["batch_sealed"]
    assert batch["charged_gpu_h"] == pytest.approx(18 / 3600)  # the watcher's measured interval


# ---------------------------------------------------------------- the AF2 receipt's stat

def test_an_af2_receipt_stat_error_is_retried_not_an_incomplete_L(bridge, tmp_path, monkeypatch):
    """An EIO from report_path.is_file() is retried; the row does not become incomplete."""
    adapter, action, _, out = _claimed_L(bridge, tmp_path)
    report = out / "af2_refilter_result.json"
    report.write_text("{}")
    row = ResultRecord("L1", [action.candidate_id], "target_frame_test", action.method_family,  {},
                        .001, "ok", {"evaluation_status": "complete"}, {})
    _fail_path(monkeypatch, "is_file", report)
    _fail_text_reads(monkeypatch, report)
    with pytest.raises(StorageWriteError):
        adapter.annotate_result(row, action, out)


@pytest.mark.parametrize("error, raised", [(EIO, StorageWriteError), (ENOENT, None)])
def test_a_frozen_input_read_while_verifying_an_L_follows_the_one_rule(bridge, tmp_path, monkeypatch, error,
                                                                         raised):
    """Same L path as the AF2 receipt test: the frozen input is controller storage (transient: retried; missing: incomplete)."""
    from trex.execution import tranche_controller as tranche_controller_module
    adapter, action, _, out = _claimed_L(bridge, tmp_path)
    frozen = adapter.frozen_parent(action)
    (out / "af2_refilter_result.json").write_text(json.dumps({
        "execution_input": {"input_sha256": frozen["file_sha256"]}, "input_pdb": frozen["path"],
        "metric_audit": {"metric_reference_sha256": frozen["reference_sha256"]}}))
    monkeypatch.setattr(tranche_controller_module, "verify_observation", lambda *a, **k: {})
    monkeypatch.setattr(tranche_controller_module.TrancheController, "_verify_evaluator", lambda self, report: None)
    real = tranche_controller_module.file_sha256
    def file_sha256(path):
        if Path(path) == Path(frozen["path"]):
            raise OSError(*error)
        return real(path)
    monkeypatch.setattr(tranche_controller_module, "file_sha256", file_sha256)
    row = ResultRecord("L1", [action.candidate_id], "target_frame_test", action.method_family,  {},
                        .001, "ok", {"evaluation_status": "complete"}, {})
    if raised is not None:
        with pytest.raises(raised):
            adapter.annotate_result(row, action, out)
    else:
        assert adapter.annotate_result(row, action, out).bins["evaluation_status"] == "incomplete"


@pytest.mark.parametrize("error, raised", [(EIO, StorageWriteError), (ENOENT, None)])
def test_an_observation_af2_report_read_follows_the_one_rule(bridge, tmp_path, monkeypatch, error, raised):
    """The observation reader of the same AF2 report: transient is retried, a missing report stays incomplete."""
    from trex.observations import ingest
    adapter, cand, oid, out = _claimed_observation(bridge, tmp_path)
    report = out / "af2_refilter_result.json"
    report.write_text("{}")
    real = ingest.file_sha256
    def file_sha256(path):
        if Path(path) == report:
            raise OSError(*error)
        return real(path)
    monkeypatch.setattr(ingest, "file_sha256", file_sha256)
    row = ResultRecord("o1", [cand.candidate_id], "target_frame_test", cand.method_family,  {},
                        .001, "ok", {"observation_id": oid, "evaluation_status": "native_complete"},
                       {"af2_report_path": str(report), "af2_report_sha256": digest("report")})
    if raised is not None:
        with pytest.raises(raised):
            adapter.annotate_result(row, cand, out)
    else:
        assert adapter.annotate_result(row, cand, out).bins["evaluation_status"] == "incomplete"


@pytest.mark.parametrize("case, failure_class", [("missing", "missing_receipt"), ("directory", "missing_receipt"),
                                                 ("permission", "io")])
def test_an_absent_or_unreadable_af2_receipt_keeps_its_evaluation_failure(bridge, tmp_path, monkeypatch, case,
                                                                            failure_class):
    from trex.observations.evaluation import EvaluationFailure
    adapter, action, _, out = _claimed_L(bridge, tmp_path)
    report = out / "af2_refilter_result.json"
    if case == "directory":
        report.mkdir()
    elif case == "permission":
        report.write_text("{}")
        _fail_text_reads(monkeypatch, report, error=EACCES)
    with pytest.raises(EvaluationFailure) as raised:  # a permission error is not retried forever
        adapter._verified_evaluation(action, out)
    assert raised.value.failure_class == failure_class


# ---------------------------------------------------------------- ledger lock and lease publication

def test_a_ledger_lock_error_is_pending_not_a_parse_failure(bridge, tmp_path, monkeypatch, fake_generator):
    """ENOLCK taking the ledger's exclusive lock is pending, not a parse failure."""
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    real_lock = tranches_module.exclusive_lock
    switch = {"on": True}
    def exclusive_lock(path):
        if switch["on"] and Path(path) == adapter.ledger.lock:
            raise OSError(37, "No locks available")
        return real_lock(path)
    monkeypatch.setattr(tranches_module, "exclusive_lock", exclusive_lock)
    slot = _finished(candidate, tmp_path / "out")
    _supervise(slot, adapter, 136.0)
    assert slot.busy and _rows(adapter.archive) == ["r1"]
    switch["on"] = False
    _supervise(slot, adapter, 500.0)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not slot.busy and _rows(adapter.archive) == ["r1"] and batch["batch_sealed"]
    assert [r["source_ref"]["local_id"] for r in batch["final_rows"]] == ["r1"]
    assert batch["charged_gpu_h"] == pytest.approx(.01) == pytest.approx(_archived_gpu_h(adapter.archive))


@pytest.mark.parametrize("landed", ["first_commit", "seal_commit", "not_landed"])
def test_a_ledger_error_around_the_replace_settles_exactly_once(bridge, tmp_path, monkeypatch, landed, fake_generator):
    """The ledger is replaced, then _durable_write's directory fsync fails (EIO) -- after the
    settlement's first commit or after the seal commit. A replace that landed is the commit (a claim
    cannot be replayed), so the settlement completes at once; an error before the replace keeps it
    pending and the retry settles once."""
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    real = tranches_module._durable_write
    disk = {"on": True}

    def write(path, text):
        if disk["on"] and Path(path) == adapter.ledger.path and landed == "not_landed":
            raise OSError(*EIO)  # before os.replace: nothing landed
        identity = real(path, text)
        if disk["on"] and Path(path) == adapter.ledger.path and (
                landed == "first_commit" or json.loads(text)["batches"]["g"]["batch_sealed"]):
            raise OSError(*EIO)
        return identity
    monkeypatch.setattr(tranches_module, "_durable_write", write)
    slot = _finished(candidate, tmp_path / "out")
    _supervise(slot, adapter, 136.0)
    assert _rows(adapter.archive) == ["r1"]
    assert slot.busy == (landed == "not_landed")
    disk["on"] = False
    state = adapter.ledger.read()
    _supervise(slot, adapter, 500.0)
    after = adapter.ledger.read()
    assert not slot.busy and _rows(adapter.archive) == ["r1"]
    if landed != "not_landed":
        assert after["revision"] == state["revision"]  # nothing left to commit
    batch = after["batches"]["g"]
    assert batch["batch_sealed"] and [r["source_ref"]["local_id"] for r in batch["final_rows"]] == ["r1"]
    assert batch["charged_gpu_h"] == pytest.approx(.01) == pytest.approx(_archived_gpu_h(adapter.archive))


# ---------------------------------------------------------------- restart worker-receipt read

def test_a_restart_receipt_read_error_fails_closed_and_the_next_restart_settles(bridge, tmp_path, monkeypatch):
    """An EIO on our own worker receipt is not "no receipt": the attempt is not closed at its cap."""
    from types import SimpleNamespace
    adapter, cand, oid, out = _claimed_observation(bridge, tmp_path)
    slot = SimpleNamespace(cand=cand, out_dir=out, launched_at=100., tick_id="t1", slot_id=0,
                           proc=SimpleNamespace(_trex_progress_path=None))
    observe_worker(slot, now=118., return_code=0)
    _dispatch(adapter.archive, slot)
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    disk = _fail_text_reads(monkeypatch, out / "trex_worker_state.json")
    with pytest.raises(RuntimeError, match=r"Cannot resume: settlement of previous workers \['d1'\] is pending"):
        _restart(adapter)
    assert "d1" not in controller._recovered_dispatch_ids(adapter.archive)
    disk["on"] = False
    _restart(adapter)
    assert adapter.recover_auxiliary_attempts()["closed_observations"] == []
    attempt = observation_ledger.records(adapter.ledger.read())[oid]["attempts"][0]
    assert attempt["charged_gpu_h"] == pytest.approx((118. - 100.) / 3600)
    _restart(adapter)  # a later restart verifies the same cost


def test_an_unreadable_receipt_while_restoring_dispatch_records_fails_closed(tmp_path, monkeypatch):
    """Same restart, one step earlier: a started dispatch known only from its receipt is not dropped."""
    from trex.execution.worker_receipts import restore_dispatch_records
    from trex.tests.fixtures.controller_integration_failure_reproductions import slot_at
    archive = Archive(tmp_path)
    directory = tmp_path / "worker_outputs" / "fixture"
    directory.mkdir(parents=True)
    slot = slot_at(directory)
    archive.append(slot.cand)
    slot.dispatch_record = DispatchRecord("d1", slot.tick_id, slot.cand.candidate_id, "started",
                                          worker_started_at=slot.launched_at, output_dir=str(directory),
                                          worker_slot=str(slot.slot_id), gpu_id=slot.gpu_id)
    observe_worker(slot, now=136, return_code=0)
    receipt = directory / "trex_worker_state.json"
    disk = _fail_text_reads(monkeypatch, receipt, receipt.resolve())
    with pytest.raises(RuntimeError, match="Cannot resume"):
        restore_dispatch_records(archive)
    assert list(archive.iter_records(DispatchRecord)) == []
    disk["on"] = False
    restore_dispatch_records(archive)
    assert [d.dispatch_id for d in archive.iter_records(DispatchRecord)] == ["d1"]


@pytest.mark.parametrize("case", ["missing", "malformed"])
def test_a_missing_or_malformed_receipt_still_means_no_receipt(bridge, tmp_path, monkeypatch, case):
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    slot = _finished(candidate, tmp_path / "out")
    slot.tick_id = "tick001"
    _dispatch(adapter.archive, slot)
    if case == "malformed":
        (slot.out_dir / "trex_worker_state.json").write_text("{not json")
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    _restart(adapter)  # unresolved (no matching receipt), not pending
    assert "d1" not in controller._recovered_dispatch_ids(adapter.archive)


# ---------------------------------------------------------------- a finalized parse failure without its record

@pytest.mark.parametrize("path", ["supervise", "drain", "restart_salvage"])
def test_restart_records_a_parse_failure_the_ledger_finalized_first(bridge, tmp_path, monkeypatch, path, fake_generator):
    """The ledger sealed the batch but the failure record was not stored: the restart records it."""
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator, 'parse_records', _malformed)
    slot = _finished(candidate, tmp_path / "out")
    slot.tick_id = "tick001"
    _dispatch(adapter.archive, slot)
    disk = _switch(monkeypatch, Archive, "_append_line", lambda _self, p, _line: Path(p).name in {
        "dispatch_records.jsonl", "result_records.jsonl"})
    if path == "supervise":
        _supervise(slot, adapter, 136.0)
        assert slot.busy  # kept; the controller then crashes before its next pass
    elif path == "drain":
        drain_worker_slots([slot], grace_seconds_per_slot=0.0, archive=adapter.archive, target=adapter.target,
                           auto_chain_sequence=[0], dependencies=_live_dependencies(), clock=lambda: 136.0,
                           operator_shutdown_reason="controller received signal 15")
        assert slot.busy  # during the exit drain: abandoned for the next restart
    else:
        observe_worker(slot, now=136.0, return_code=0)
        with pytest.raises(StorageWriteError):
            _restart(adapter)  # the salvage's parser failure; its record hits ENOSPC
    assert adapter.ledger.read()["batches"]["g"]["batch_sealed"] and _rows(adapter.archive) == []
    disk["on"] = False
    _restart(adapter)
    batch = adapter.ledger.read()["batches"]["g"]
    assert _rows(adapter.archive) == ["parsefail"]
    assert len([d for d in adapter.archive.iter_records(DispatchRecord) if d.status == "parse_failed"]) == 1
    assert _archived_gpu_h(adapter.archive) == pytest.approx(batch["charged_gpu_h"]) == pytest.approx(.01)
    assert "d1" in controller._recovered_dispatch_ids(adapter.archive)
    _restart(adapter)
    adapter.assert_recovery_settled()


def test_other_finalized_cost_mismatches_still_refuse(bridge, tmp_path, monkeypatch, fake_generator):
    """Guard: only "no terminal row and archived < finalized" is completed; a terminal row that disagrees refuses."""
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [])
    slot = _finished(candidate, tmp_path / "out")
    slot.tick_id = "tick001"
    observe_worker(slot, now=136.0, return_code=0)
    _dispatch(adapter.archive, slot)
    _parse(slot, adapter, .01)  # a completion row; sealed at .01
    adapter.ledger._mutate("fixture_overcharge", {}, lambda s: s["batches"]["g"].update(charged_gpu_h=.02))
    with pytest.raises(RuntimeError, match="Finalized worker cost differs"):
        _restart(adapter)
    assert _rows(adapter.archive) == ["completion"]


# ---------------------------------------------------------------- paired-inadmissible endpoint receipts

def _paired_endpoint(bridge, tmp_path):
    from trex.af2_observation import file_sha256
    from trex.proton.contracts import arm_key, paired_arms
    adapter, candidate, _ = bridge
    group = digest("over-cap-block")
    keys = [arm_key(group, a) for a in paired_arms()]
    adapter.ledger._mutate("fixture_paired_block", {}, lambda s: s["batches"]["g"].update(
        admission_mode="paired_block", paired_group_id=group, paired_design_keys=keys,
        charged_cpu_core_h=0., cpu_cap_core_h=.4))
    proton = replace(candidate, method_family="proton_pottsmpnn_redesign",
                     intent_contract={"proton_execution": {"request": {"cpu_threads": 4}}})
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    receipt = tmp_path / "over_cap.json"
    receipt.write_text(json.dumps({"status": "inadmissible", "design_key": keys[7],
                                   "inadmissible_reason": "canonical_edit_cap_exceeded",
                                   "canonical_sequence": sequence}))
    adapter.archive.append(ResultRecord(
        "over_cap", [candidate.candidate_id], adapter.target.target_id, "proton_pottsmpnn_redesign",  {}, 
         0., "ok",
        {"native_stage": "terminal_solver_endpoint_inadmissible", "proton_arm_status": "inadmissible",
         "proton_design_key": keys[7], "comparison_group_id": group,
         "inadmissible_reason": "canonical_edit_cap_exceeded", "binder_sequence": sequence,
         "evaluation_status": "not_admitted_inadmissible"},
        {"proton_receipt": str(receipt), "proton_receipt_sha256": file_sha256(receipt)}))
    return adapter, proton, receipt, keys[7]


def test_a_paired_endpoint_receipt_read_error_is_retried_not_an_invalid_final(bridge, tmp_path, monkeypatch):
    adapter, proton, receipt, key = _paired_endpoint(bridge, tmp_path)
    disk = _fail_path(monkeypatch, "open", receipt)
    with pytest.raises(StorageWriteError):
        adapter.observe_generation(proton, cumulative_gpu_h=.001, final=True)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not batch.get("invalid_finals") and not batch["batch_sealed"]
    disk["on"] = False
    adapter.observe_generation(proton, cumulative_gpu_h=.001, final=True)
    assert adapter.ledger.summary()["batches"]["g"]["paired_inadmissible_design_keys"] == [key]
    assert not adapter.ledger.read()["batches"]["g"].get("invalid_finals")


def test_a_missing_paired_endpoint_receipt_stays_unverified(bridge, tmp_path):
    """Guard: an absent native receipt keeps the existing rejection."""
    adapter, proton, receipt, _ = _paired_endpoint(bridge, tmp_path)
    receipt.unlink()
    adapter.observe_generation(proton, cumulative_gpu_h=.001, final=True)
    reasons = [v["reason"] for v in adapter.ledger.read()["batches"]["g"]["invalid_finals"].values()]
    assert len(reasons) == 1 and reasons[0].startswith("inadmissible_endpoint_unverified")


# ---------------------------------------------------------------- one timestamp per incremental pass

def test_an_incremental_pass_charges_at_its_receipt_time(bridge, tmp_path, monkeypatch, fake_generator):
    """Receipt at t1, an empty incremental charge at t2 > t1: a crash does not give "Native charge decreases"."""
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [])
    adapter.ledger.dispatch_generation("g", token="tok")
    out = tmp_path / "out"
    out.mkdir()
    slot = WorkerSlot(0, "1", proc=FakeProcess(return_code=None), cand=candidate, out_dir=out, launched_at=1000.0)
    slot.tick_id = "tick001"
    _dispatch(adapter.archive, slot)
    ticks = itertools.count(1199.0, 0.5)  # every clock read is later than the one before
    supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                           dependencies=_dependencies(parse_incremental=controller._archive_incremental_output),
                           clock=lambda: next(ticks))
    receipt = json.loads((out / "trex_worker_state.json").read_text())
    assert adapter.ledger.read()["batches"]["g"]["charged_gpu_h"] == pytest.approx(receipt["elapsed_gpu_h"], abs=1e-12)
    # The controller crashes (the worker is fenced); the restart salvages from the receipt.
    _restart(adapter)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and batch["charged_gpu_h"] == pytest.approx(receipt["elapsed_gpu_h"])
    assert _archived_gpu_h(adapter.archive) == pytest.approx(batch["charged_gpu_h"])


# ---------------------------------------------------------------- listing the archived result IDs

def test_an_archive_read_error_listing_result_ids_is_pending_not_an_empty_set(bridge, tmp_path, monkeypatch, fake_generator):
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    real = adapter.archive.iter_records
    calls = {"n": 0, "fail": {1}}
    def iter_records(cls, **kwargs):
        if cls is ResultRecord:
            calls["n"] += 1
            if calls["n"] in calls["fail"]:
                raise OSError(*EIO)  # the first ResultRecord read of a parse: the existing-ID listing
        return real(cls, **kwargs)
    monkeypatch.setattr(adapter.archive, "iter_records", iter_records)
    slot = _finished(candidate, tmp_path / "out")
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)
    assert _rows(adapter.archive) == [] and not adapter.ledger.read()["batches"]["g"]["batch_sealed"]
    calls["fail"] = set()
    _parse(slot, adapter, .05)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and [r["source_ref"]["local_id"] for r in batch["final_rows"]] == ["r1"]
    assert batch["charged_gpu_h"] == pytest.approx(.01)


# ---------------------------------------------------------------- a pending copy's in-flight interval

def test_a_copy_pending_on_its_marker_stops_at_the_watchers_end(bridge, tmp_path, monkeypatch, fake_generator):
    from trex.execution.worker_accounting import slot_inflight_gpu_h
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    adapter.adaptive = True
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    slot = _finished(candidate, tmp_path / "out")
    slot.proc._trex_completed_at = 118.0  # the watcher's in-memory end; its marker carries the same ended_at
    disk = _fail_text_reads(monkeypatch, _marker(adapter, slot, ended_at=118.0))
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, (5000. - 100.) / 3600)
    assert slot_inflight_gpu_h(slot, now=9000.) == pytest.approx(18 / 3600)  # up to the watcher's end, not to now
    disk["on"] = False
    _parse(slot, adapter, (9000. - 100.) / 3600)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and batch["charged_gpu_h"] == pytest.approx(18 / 3600)


# ---------------------------------------------------------------- a deterministic ledger error, every restart

def test_every_restart_refuses_an_unsettled_ledger_error_with_the_typed_error(bridge, tmp_path, monkeypatch):
    """Every restart, not only the first, raises the typed error instead of the raw ValueError."""
    adapter, action, oid, out = _claimed_L(bridge, tmp_path)
    slot = _finished(action, out)
    slot.tick_id = "tick001"
    observe_worker(slot, now=136.0, return_code=0)
    _dispatch(adapter.archive, slot)
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    def integrity_error(*_args, **_kwargs):
        raise ValueError("Terminal attempt replay changed measured cost")
    monkeypatch.setattr(adapter.ledger, "finish_evaluation", integrity_error)
    typed = (r"Cannot resume: previous worker d1 is not settled in the tranche ledger "
             r"\(ValueError: Terminal attempt replay changed measured cost\); no new workers started")
    with pytest.raises(RuntimeError, match=typed):
        _restart(adapter)
    key = launch_key(slot)
    assert [r for r in adapter.archive.iter_records(ResultRecord)
            if r.bins.get("worker_launch_key") == key and r.result_id.startswith("worker_completion_")]
    for _ in range(2):  # now through the terminal-row branch
        with pytest.raises(RuntimeError, match=typed):
            _restart(adapter)
    assert not adapter.ledger.read()["obligations"][oid]["attempts"][-1].get("finish_sha256")
    assert "d1" not in controller._recovered_dispatch_ids(adapter.archive)


def test_a_storage_error_in_the_terminal_row_branch_is_pending(bridge, tmp_path, monkeypatch, fake_generator):
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [])
    slot = _finished(candidate, tmp_path / "out")
    slot.tick_id = "tick001"
    observe_worker(slot, now=136.0, return_code=0)
    _dispatch(adapter.archive, slot)
    disk = _switch(monkeypatch, tranches_module, "_durable_write",
                   lambda path, text: path == adapter.ledger.path and '"batch_sealed":true' in text)
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)  # the completion row is archived; the seal fails
    with pytest.raises(RuntimeError, match=r"Cannot resume: settlement of previous workers \['d1'\] is pending"):
        _restart(adapter)
    disk["on"] = False
    _restart(adapter)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and batch["charged_gpu_h"] == pytest.approx(_archived_gpu_h(adapter.archive))
