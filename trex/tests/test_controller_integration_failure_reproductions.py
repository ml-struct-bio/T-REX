"""Portable reproductions of integration failures; no model or GPU needed."""
import time
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trex import controller
from trex.archive import Archive
from trex.campaign.execution_policy import ExecutionConfig
from trex.campaign.status import collect_campaign_status
from trex.execution.failure_evidence import summarize_failures
from trex.execution.failure_evidence import classify_worker_failure
from trex.execution.worker_accounting import append_charged_result, launch_key, terminal_result_id
from trex.execution.worker_receipts import observe_worker
from trex.tick.archive_snapshot import build_work_records
from trex.schemas import DispatchRecord, ResultRecord
from trex.tests.fixtures.worker_supervision import _worker_slot, FakeProcess
from trex.tests.fixtures.event_driven_controller import _record_frozen_runtime
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401 - fixture graph
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401


from trex.tests.fixtures.controller_integration_failure_reproductions import record, slot_at  # noqa: F401


@pytest.mark.parametrize("code,category,certainty", [(-1, "timeout", "controller_event"),
                                                     (1, "unknown", "unresolved")])
def test_unclassified_worker_log_reaches_next_failure_evidence(tmp_path, code, category, certainty):
    slot = slot_at(tmp_path)
    (tmp_path / "worker.log").write_text("old noise\n" * 10000 + "Stage 4: refinement\nRuntimeError: incomplete observation\n")
    bins, artifacts = classify_worker_failure(slot, return_code=code)
    assert bins["failure_category"] == category
    assert bins["failure_certainty"] == certainty
    assert "incomplete observation" in bins["failure_excerpt"]
    assert 0 < len(bins["failure_excerpt"]) <= 500
    failure = replace(record(slot), exit_status="timeout" if code == -1 else "nonzero_exit",
                      bins=bins, artifacts=artifacts)
    assert summarize_failures([failure])[1][0]["excerpt"] == bins["failure_excerpt"]


@pytest.mark.parametrize("backend", ["tpu", "rocm"])
@pytest.mark.parametrize("code,category", [(-1, "timeout"), (1, "unknown")])
def test_optional_jax_backend_probe_is_not_input_failure(tmp_path, backend, code, category):
    slot = slot_at(tmp_path)
    text = (f"[2026-09-30 01:44:17,103][jax._src.xla_bridge][INFO] - Unable to initialize backend '{backend}': "
            "INTERNAL: Failed to open libtpu.so: libtpu.so: cannot open shared object file: No such file or directory\n"
            "Stage 1: running on CUDA\n")
    (tmp_path / "worker.log").write_text(text)
    bins, artifacts = classify_worker_failure(slot, return_code=code)
    assert bins["failure_category"] == category
    assert "libtpu" not in bins["failure_excerpt"]
    assert "running on CUDA" in bins["failure_excerpt"]
    assert artifacts["failure_log_tail_sha256"] == hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("error,category", [("FileNotFoundError: target.pdb", "input"),
                                          ("CUDA out of memory", "oom")])
def test_real_failure_after_optional_jax_probe_is_preserved(tmp_path, error, category):
    slot = slot_at(tmp_path)
    (tmp_path / "worker.log").write_text(
        "INFO:jax._src.xla_bridge:Unable to initialize backend 'tpu': No such file or directory\n" + error)
    bins, _ = classify_worker_failure(slot, return_code=1)
    assert bins["failure_category"] == category
    assert bins["failure_excerpt"] == error


def test_unexpected_parser_failure_charges_only_unarchived_delta_and_replay_is_idempotent(tmp_path, monkeypatch):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    append_charged_result(archive, slot, record(slot), observed_at=time.time())
    monkeypatch.setattr(controller.time, "time", lambda: 136)
    controller._append_parse_failed_dispatch_record(archive, slot, "RuntimeError: bad row", target_id="fixture")
    monkeypatch.setattr(controller.time, "time", lambda: 200)
    controller._append_parse_failed_dispatch_record(archive, slot, "RuntimeError: bad row", target_id="fixture")
    assert sum(r.gpu_h for r in archive.iter_records(ResultRecord)) == pytest.approx(.010)
    assert len(list(archive.iter_records(DispatchRecord))) == 1
    failure = list(archive.iter_records(ResultRecord))[-1]
    assert failure.bins["failure_category"] == "parser"
    assert failure.metrics == {}


def test_partial_append_recovery_does_not_double_charge_successful_rows(tmp_path, monkeypatch, fake_generator):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    clock = [136.0]
    monkeypatch.setattr(controller.time, "time", lambda: clock[0])
    records = [record(slot, "r1", 99), record(slot, "r2", 99)]
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: records)
    real_append = archive.append
    def fail_second(r):
        if isinstance(r, ResultRecord) and r.result_id == "r2":
            raise OSError("simulated partial archive failure")
        return real_append(r)
    monkeypatch.setattr(archive, "append", fail_second)
    with pytest.raises(OSError):
        controller._parse_and_archive_worker_output(slot, return_code=0, archive=archive,
            target=SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[]), auto_chain_sequence=[0],
            elapsed_gpu_hours=.010)
    assert slot.archived_elapsed_gpu_h == pytest.approx(.005)
    monkeypatch.setattr(archive, "append", real_append)
    # Reconstruct in-memory state from the same durable launch identity.
    clock[0] = 172.0
    fresh = slot_at(tmp_path)
    controller._parse_and_archive_worker_output(fresh, return_code=0, archive=archive,
        target=SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[]), auto_chain_sequence=[0],
        elapsed_gpu_hours=.010)
    assert {r.result_id for r in archive.iter_records(ResultRecord)} == {"r1", "r2"}
    assert sum(r.gpu_h for r in archive.iter_records(ResultRecord)) == pytest.approx(.010)
    restored = {r.result_id: r for r in Archive(archive.root).iter_records(ResultRecord)}
    assert float(restored["r1"].bins["worker_observed_at"]) == 136.0
    assert float(restored["r2"].bins["worker_observed_at"]) == 172.0


@pytest.mark.parametrize("return_code", [0, 1])
def test_final_reparse_settles_incremental_results_once(tmp_path, monkeypatch, return_code, fake_generator):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    target = SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[])
    design = replace(record(slot), artifacts={"pdb_path": str(tmp_path / "design.pdb")})
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *args: [design])
    (tmp_path / "worker.log").write_text("CUDA out of memory: fixture\n")

    assert controller._parse_and_archive_worker_output(
        slot, return_code=0, archive=archive, target=target, auto_chain_sequence=[0],
        elapsed_gpu_hours=.008, incremental=True,
    ) == 1
    assert controller._parse_and_archive_worker_output(
        slot, return_code=return_code, archive=archive, target=target, auto_chain_sequence=[0],
        elapsed_gpu_hours=.010,
    ) == 0

    fresh = slot_at(tmp_path)
    archive = Archive(tmp_path)
    assert controller._parse_and_archive_worker_output(
        fresh, return_code=return_code, archive=archive, target=target, auto_chain_sequence=[0],
        elapsed_gpu_hours=.010,
    ) == 0
    original, terminal = archive.iter_records(ResultRecord)
    assert original.result_id == design.result_id
    assert original.gpu_h == pytest.approx(.008)
    assert terminal.result_id == terminal_result_id(fresh, .010, "completion")
    assert terminal.gpu_h == pytest.approx(.002)
    assert fresh.archived_elapsed_gpu_h == pytest.approx(.010)
    assert not terminal.metrics and "pdb_path" not in terminal.artifacts
    assert "completion_after_incremental_parse" not in terminal.bins
    assert terminal.bins["return_code"] == str(return_code)
    assert "failure_return_code" not in terminal.bins
    assert list(archive.iter_records(DispatchRecord)) == []
    if return_code == 0:
        assert terminal.exit_status == "no_artifacts"
        assert terminal.bins["accounting_only"] == "1"
        assert "failure_category" not in terminal.bins
    else:
        assert terminal.exit_status == "nonzero_exit"
        assert terminal.bins["failure_category"] == "oom"
        assert terminal.bins["failure_excerpt"] == "CUDA out of memory: fixture"
        assert "accounting_only" not in terminal.bins


def test_zero_delta_never_resurrects_parser_estimated_cost(tmp_path, monkeypatch, fake_generator):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    append_charged_result(archive, slot, record(slot, cost=.010), observed_at=time.time())
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [record(slot, "new", 99)])
    controller._parse_and_archive_worker_output(slot, return_code=0, archive=archive,
        target=SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[]), auto_chain_sequence=[0], elapsed_gpu_hours=.010)
    assert list(archive.iter_records(ResultRecord))[-1].gpu_h == 0


@pytest.mark.parametrize("log,code,expected", [
    ("XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory allocating 38190000000 bytes", 1, "oom"),
    ("exit code 1", 1, "unknown"),
    ("running", -1, "timeout"),
    ("FileNotFoundError: input.pdb", 1, "input"),
    ("omegaconf.errors.InterpolationKeyError: target_dict_cfg.fixture.binder_length[0] not found", 1, "input"),
    ("omegaconf.errors.InterpolationResolutionError: Environment variable DATA_PATH not found", 1, "input"),
])
def test_failure_classification_uses_observed_evidence(tmp_path, log, code, expected):
    slot = slot_at(tmp_path)
    (tmp_path / "worker.log").write_text(log)
    bins, artifacts = classify_worker_failure(slot, return_code=code)
    assert bins["failure_category"] == expected
    assert artifacts["failure_log_tail_sha256"] == hashlib.sha256(log.encode()).hexdigest()
    assert bins["failure_excerpt"] == log
    assert "failure_interpretation" not in bins




def test_checkpoint_keeps_scientific_cutoff_separate(tmp_path):
    (tmp_path / "campaign_resolved.json").write_text(json.dumps({'schema': 'trex.paired-job', "target_id": "fixture"}))
    (tmp_path / "controller_checkpoint.json").write_text(json.dumps({'schema': 'trex.controller-checkpoint',
        "target_id": "fixture", "updated_at_unix": 100, "elapsed_wall_h": 2, "remaining_wall_h": 3}))
    status = collect_campaign_status(tmp_path)
    assert status.campaign_input["target_id"] == "fixture"
    assert status.runtime_checkpoint["elapsed_wall_h"] == 2
    assert status.latest_evidence is None


def test_unknown_resolved_schema_uses_provenance_with_warning(tmp_path):
    (tmp_path / "campaign_resolved.json").write_text('{"schema_version":"unknown"}')
    (tmp_path / "run_provenance.json").write_text('{"target":{"target_id":"fixture"}}')
    status = collect_campaign_status(tmp_path)
    assert status.campaign_input["target_id"] == "fixture"
    assert status.input_artifact_status == "provenance_fallback"
    assert status.warnings


@pytest.mark.parametrize("value", [
    {"adaptive_timeout": {"max_extension_s": float("inf")}},
    {"adaptive_timeout": {"enabled": "yes"}},
    {"bindcraft_memory_fraction": .99},
    {"complexa_max_batch_size": 2.5},
    {"cleanup_reserve_s": -1},
])
def test_invalid_execution_policies_fail_before_dispatch(value):
    with pytest.raises(ValueError):
        ExecutionConfig.parse(value)


def test_durable_receipt_has_launch_identity_and_known_cost_scope(tmp_path):
    slot = slot_at(tmp_path)
    observe_worker(slot, now=118)
    path = tmp_path / "trex_worker_state.json"
    assert json.loads(path.read_text())["cost_scope"] == "last_observed_lower_bound"
    observe_worker(slot, now=136, return_code=1)
    final = json.loads(path.read_text())
    assert final["worker_launch_key"] == launch_key(slot)
    assert final["elapsed_gpu_h"] == pytest.approx(.010)
    assert final["cost_scope"] == "observed_complete"


def test_restart_salvages_known_output_before_relaunch_and_replays_once(tmp_path, monkeypatch, fake_generator):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    archive.append(slot.cand)
    observe_worker(slot, now=136, return_code=0)
    archive.append(DispatchRecord("d1", slot.tick_id, slot.cand.candidate_id, "started",
        worker_started_at=100, output_dir=str(tmp_path), worker_slot="0", gpu_id="1"))
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *a: [record(slot, "recovered", 99)])
    for _ in range(2):
        controller._recover_worker_outputs(archive, SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[]), [0])
    results = list(archive.iter_records(ResultRecord))
    assert sum(r.gpu_h for r in results) == pytest.approx(.010)
    assert sum(r.result_id == "recovered" for r in results) == 1
    assert len(results) == 1  # the recovery audit is the sidecar index, not a result row.
    index = [json.loads(line) for line in (tmp_path / controller.RECOVERED_DISPATCHES_FILE).read_text().splitlines()]
    assert [(row["dispatch_id"], row["outcome"]) for row in index] == [("d1", "salvaged")]


def test_restart_does_not_reparse_finalized_operator_stop(tmp_path, monkeypatch, fake_generator):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    archive.append(slot.cand)
    dispatch = DispatchRecord("d-stop", slot.tick_id, slot.cand.candidate_id, "started",
        worker_started_at=slot.launched_at, output_dir=str(tmp_path),
        worker_slot=str(slot.slot_id), gpu_id=slot.gpu_id)
    archive.append(dispatch)
    observe_worker(slot, now=136, return_code=-1)
    terminal = replace(record(slot, terminal_result_id(slot, .010, "completion"), .010),
                       exit_status="timeout", bins={"failure_category": "timeout"})
    append_charged_result(archive, slot, terminal, observed_at=time.time())
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator, 'parse_records',
                        Mock(side_effect=AssertionError("finalized worker must not be reparsed")))
    for _ in range(2):
        controller._recover_worker_outputs(archive, SimpleNamespace(target_id="fixture"), [0])
    results = list(archive.iter_records(ResultRecord))
    assert len(results) == 1  # Original terminal receipt; no marker row.
    assert sum(r.gpu_h for r in results) == pytest.approx(.010)
    assert sum(r.exit_status == "timeout" for r in results) == 1
    index = (tmp_path / controller.RECOVERED_DISPATCHES_FILE).read_text().splitlines()
    assert len(index) == 1 and json.loads(index[0])["outcome"] == "terminal_result_archived"


def test_interrupted_configuration_is_not_reported_as_runtime_failure(tmp_path):
    slot = slot_at(tmp_path)
    action = slot.cand
    dispatch = DispatchRecord("d-stop", slot.tick_id, action.candidate_id, "started",
        worker_started_at=slot.launched_at, output_dir=str(tmp_path),
        worker_slot=str(slot.slot_id), gpu_id=slot.gpu_id)
    observe_worker(slot, now=136, return_code=-1)
    history = build_work_records([action], [dispatch],
        interrupted_candidate_ids={action.candidate_id})
    assert history["entries"][0]["state"] == "operator_interrupted"


def test_short_archive_writes_are_completed(tmp_path, monkeypatch):
    import os
    actual = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: actual(fd, data[:7]))
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    archive.append(record(slot))
    assert [r.result_id for r in archive.iter_records(ResultRecord)] == ["prior"]


def test_failed_dispatch_audit_is_recovered_from_receipt_once(tmp_path, monkeypatch):
    from trex.execution.worker_receipts import retry_dispatch_record, restore_dispatch_records
    archive = Archive(tmp_path)
    directory = tmp_path / 'worker_outputs' / 'fixture'
    directory.mkdir(parents=True)
    slot = slot_at(directory)
    archive.append(slot.cand)
    dispatch = DispatchRecord('d1', slot.tick_id, slot.cand.candidate_id, 'started',
        worker_started_at=slot.launched_at, output_dir=str(directory), worker_slot=str(slot.slot_id), gpu_id=slot.gpu_id)
    slot.dispatch_record = slot.pending_dispatch_record = dispatch
    real_append = archive.append
    monkeypatch.setattr(archive, 'append', Mock(side_effect=OSError('disk busy')))
    retry_dispatch_record(slot, archive)
    assert slot.pending_dispatch_record is dispatch
    observe_worker(slot, now=136, return_code=0)
    monkeypatch.setattr(archive, 'append', real_append)
    restore_dispatch_records(archive)
    retry_dispatch_record(slot, archive)
    restore_dispatch_records(archive)
    assert slot.pending_dispatch_record is None
    assert [d.dispatch_id for d in archive.iter_records(DispatchRecord)] == ['d1']


@pytest.mark.parametrize('bad', [float('inf'), float('nan'), -1])
def test_invalid_receipt_cost_is_never_recovered(tmp_path, bad):
    from trex.execution.worker_receipts import valid_receipt
    slot = slot_at(tmp_path)
    observe_worker(slot, now=136)
    receipt = json.loads((tmp_path / 'trex_worker_state.json').read_text())
    receipt['elapsed_gpu_h'] = bad
    assert not valid_receipt(receipt, slot)


def test_failed_failure_audit_cannot_skip_other_workers_during_shutdown(tmp_path):
    from trex.execution.worker_supervision import drain_worker_slots, WorkerSupervisionDependencies
    first, second = slot_at(tmp_path), slot_at(tmp_path)
    parser = Mock(side_effect=[ValueError('bad parser'), 1])
    deps = WorkerSupervisionDependencies(parse_worker_output=parser,
        parse_incremental_output=Mock(), record_parse_failure=Mock(side_effect=OSError('disk busy')),
        terminate_worker_process=Mock(), resolve_hard_ceiling_seconds=Mock())
    result = drain_worker_slots([first, second], grace_seconds_per_slot=1, archive=Archive(tmp_path),
        target=SimpleNamespace(target_id='fixture'), auto_chain_sequence=[0], dependencies=deps, clock=lambda:136)
    assert parser.call_count == 2
    assert result.parse_failures == 1 and result.archived_results == 1
    assert not first.busy and not second.busy


def test_partial_failed_write_rolls_back_just_the_incomplete_line(tmp_path, monkeypatch):
    import os
    actual = os.write
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    archive.append(record(slot, 'first'))
    calls = 0
    def fail_after_prefix(fd, data):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('write interruption')
        return actual(fd, data[:8])
    monkeypatch.setattr(os, 'write', fail_after_prefix)
    with pytest.raises(OSError):
        archive.append(record(slot, 'second'))
    monkeypatch.setattr(os, 'write', actual)
    archive.append(record(slot, 'second'))
    assert [r.result_id for r in archive.iter_records(ResultRecord)] == ['first', 'second']
    assert not archive.read_skip_counts()


def test_corrupt_archive_fails_closed_before_cost_reconciliation(tmp_path):
    from trex.execution.worker_accounting import recover_cost
    archive = Archive(tmp_path)
    (tmp_path / 'result_records.jsonl').write_text('{truncated\n')
    with pytest.raises(ValueError, match='unreadable ResultRecord'):
        recover_cost(archive, slot_at(tmp_path))


def test_submission_receipt_prevents_repeating_an_unknown_or_completed_submission(tmp_path):
    from trex.campaign.submission import reserve_submission, finish_submission
    from trex.campaign.config import ConfigError
    path = reserve_submission(tmp_path, 'config hash', 'fixture-1')
    with pytest.raises(ConfigError, match='already exists'):
        reserve_submission(tmp_path, 'config hash', 'fixture-1')
    finish_submission(path, SimpleNamespace(returncode=0, stdout='Submitted batch job 42\n', stderr=''))
    assert json.loads(path.read_text())['job_id'] == '42'
    with pytest.raises(ConfigError, match='already exists'):
        reserve_submission(tmp_path, 'different hash', 'fixture-1')


def test_controller_releases_archive_lease_after_drain_even_when_drain_fails(tmp_path, monkeypatch):
    import os
    events = []
    def fake_main(*args, cleanup_callbacks, **kwargs):
        fd = controller._acquire_controller_lock(tmp_path)
        cleanup_callbacks.append(lambda: (events.append('close'), os.close(fd)))
        def drain():
            events.append('drain')
            with pytest.raises(SystemExit, match='active controller'):
                controller._acquire_controller_lock(tmp_path)
            raise OSError('drain fixture')
        cleanup_callbacks.append(drain)
    monkeypatch.setattr(controller, '_main', fake_main)
    with pytest.raises(OSError, match='drain fixture'):
        controller.main([])
    assert events == ['drain', 'close']
    fd = controller._acquire_controller_lock(tmp_path)
    os.close(fd)


def test_unfenced_prior_worker_blocks_all_new_work_even_without_a_receipt(tmp_path, monkeypatch):
    archive = Archive(tmp_path)
    archive.append(DispatchRecord('old-dispatch', 'old-tick', 'old-candidate', 'started'))
    monkeypatch.setattr(controller, '_fence_started_dispatch_for_recovery', lambda d: False)
    parser = Mock()
    monkeypatch.setattr(controller, '_parse_and_archive_worker_output', parser)
    with pytest.raises(RuntimeError, match='no new workers started'):
        controller._recover_worker_outputs(archive, SimpleNamespace(target_id='fixture'), [0])
    parser.assert_not_called()


def test_restart_index_skips_handled_dispatches_and_old_markers_stay_out_of_evidence(tmp_path, monkeypatch, fake_generator):
    """A second restart handles nothing again; old marker rows never reach tick evidence."""
    from trex.tick.archive_snapshot import load_tick_archive_snapshot
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    archive.append(slot.cand)
    observe_worker(slot, now=136, return_code=0)
    archive.append(DispatchRecord("d9", slot.tick_id, slot.cand.candidate_id, "started",
        worker_started_at=100, output_dir=str(tmp_path), worker_slot="0", gpu_id="1"))
    parse = Mock(return_value=[record(slot, "design9", 99)])
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator, 'parse_records', parse)
    target = SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[])
    controller._recover_worker_outputs(archive, target, [0])
    controller._recover_worker_outputs(archive, target, [0])
    assert parse.call_count == 1 and controller._recovered_dispatch_ids(archive) == {"d9"}
    legacy_marker = replace(record(slot, "recovery_old", 0.), exit_status="no_artifacts", gpu_h=0.,
                            bins={"accounting_only": "1", "recovered_dispatch_id": "d-old"})
    archive.append(legacy_marker)
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    snapshot = load_tick_archive_snapshot(archive, "fixture")
    assert "recovery_old" not in {r.result_id for r in snapshot.target_results}


def test_one_collection_batch_uses_one_real_observation_time(tmp_path, monkeypatch):
    from trex.execution.adaptive_progress import AdaptiveTimeoutConfig, result_progress
    from trex.output_identity import annotate_output_identity
    from trex.tests.fixtures.output_identity import _pdb

    archive = Archive(tmp_path / "archive")
    slot = slot_at(tmp_path, "structure_refilter")
    target = _pdb(tmp_path / "target.pdb", {"A": ["ALA", "GLY"]})
    monkeypatch.setattr(controller, "TARGET_PDB_PATH", target)
    records = []
    for index, residues in enumerate([
        ["SER", "THR"], ["VAL", "LEU"], ["PHE", "ASN"], ["LYS", "TRP"],
    ]):
        pdb = _pdb(tmp_path / f"design{index}.pdb", {"A": ["ALA", "GLY"], "B": residues})
        row = replace(record(slot, f"batch{index}", 99.0), method_family="structure_refilter",
                      metrics={"pLDDT": 95.0, "iPAE": .1, "binder_scRMSD": 1.0},
                      bins={"scoring_protocol_status": "verified"}, artifacts={"pdb_path": str(pdb)})
        records.append(annotate_output_identity(row, target_pdb=target, target_chains=["A"]))
    monkeypatch.setattr(controller, "parse_af2_refilter_output", lambda *_: records)
    clock = [3700.0]
    monkeypatch.setattr(controller.time, "time", lambda: clock[0])
    real_append = controller.append_charged_result

    def delayed_append(*args, **kwargs):
        # Slow per-row work cannot turn one collection into successive observations.
        clock[0] += 180.0
        return real_append(*args, **kwargs)

    monkeypatch.setattr(controller, "append_charged_result", delayed_append)
    count = controller._parse_and_archive_worker_output(
        slot, return_code=0, archive=archive,
        target=SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[]),
        auto_chain_sequence=[0], elapsed_gpu_hours=1.0,
    )
    rows = list(archive.iter_records(ResultRecord))
    assert count == 4 and len(rows) == 4
    assert {float(r.bins["worker_observed_at"]) for r in rows} == {3700.0}
    assert all(r.gpu_h == pytest.approx(.25) for r in rows)
    assert slot.archived_elapsed_gpu_h == pytest.approx(1.0)
    progress = result_progress(archive, slot, now=clock[0], config=AdaptiveTimeoutConfig())
    assert progress.valid_observations == 4 and progress.improvement_credits == 1


def test_incremental_collections_keep_separate_times_and_replay_keeps_originals(tmp_path, monkeypatch, fake_generator):
    archive = Archive(tmp_path / "archive")
    slot = slot_at(tmp_path)
    records = [record(slot, f"incremental{i}", 99.0) for i in range(3)]
    available = [records[:2]]
    clock = [1900.0]
    monkeypatch.setattr(controller.time, "time", lambda: clock[0])
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *_: available[0])
    kwargs = dict(return_code=0, archive=archive,
                  target=SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[]),
                  auto_chain_sequence=[0], incremental=True)
    assert controller._parse_and_archive_worker_output(slot, elapsed_gpu_hours=.5, **kwargs) == 2
    clock[0] = 3700.0
    available[0] = records
    assert controller._parse_and_archive_worker_output(slot, elapsed_gpu_hours=1.0, **kwargs) == 1
    rows = {r.result_id: r for r in Archive(archive.root).iter_records(ResultRecord)}
    assert [float(rows[f"incremental{i}"].bins["worker_observed_at"]) for i in range(3)] == [1900.0, 1900.0, 3700.0]
    assert sum(r.gpu_h for r in rows.values()) == pytest.approx(1.0)
    original = (archive.root / "result_records.jsonl").read_bytes()
    clock[0] = 7300.0
    assert controller._parse_and_archive_worker_output(slot, elapsed_gpu_hours=1.0, **kwargs) == 0
    assert (archive.root / "result_records.jsonl").read_bytes() == original
    assert slot.archived_elapsed_gpu_h == pytest.approx(1.0)
