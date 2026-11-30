"""CPU lifecycle acceptance: real main cleanup/restart and adaptive admission ownership.

Native predictors/provider calls and scheduler receipts are fixtures. Real CPU
children exercise process cleanup; these are not molecular-performance tests.
"""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
import signal
import subprocess
import sys
import time

import pytest

from trex import campaign_contract, controller
from trex.archive import Archive
from trex.campaign.runtime import ControllerLoopConfig, RuntimePaths
from trex.evidence_reducer import _family_signals
from trex.evaluation_policy import record_binding
from trex.execution import allocation_accounting as accounting
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import ActionRejected, apply_actions
from trex.execution.progress_checkpoint import ProgressCheckpointResult
from trex.execution.tranche_controller import TrancheController
from trex.execution.tranches import TrancheLedger
from trex.identity import digest
from trex.schemas import LaunchDecision, ResultRecord, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, built  # noqa: F401
from trex.tests.fixtures.launch_proposal_execution import _proposed
from trex.tests.fixtures.sequence_tranches import complete
from trex.tests.fixtures.tranche_controller import bridge, write_pdb  # noqa: F401
from trex.tests.fixtures import fake_generator_plugin


def _slurm_reader(monkeypatch):
    """Exact completed old allocation and current running allocation; no Slurm calls."""
    records = {}
    def read(job_id, **kwargs):
        return dict(records[str(job_id)])
    monkeypatch.setattr(accounting, "read_slurm", read)
    return records


def _bind_job(monkeypatch, records, job_id, *, start=None):
    start = time.time() if start is None else start
    records[str(job_id)] = {"job_id": str(job_id), "start": start, "end": None,
                           "allocated_gpu_count": 4, "state": "RUNNING"}
    monkeypatch.setenv("SLURM_JOB_ID", str(job_id))
    monkeypatch.setenv("SLURM_JOB_START_TIME", str(start))
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(start + 12 * 3600))
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "4")
    monkeypatch.setenv("TREX_CHARGED_GPUS", "4")
    return start


def _begin(adapter):
    return accounting.begin(adapter, max_wall_h=12., worker_gpu_count=4,
                            allocated_gpu_count=4, deadline=time.time() + 12 * 3600)


def _launch_native_record(candidate_id, target_id, pdb):
    from trex.af2_protocol import selected_protocol
    return ResultRecord("native:" + candidate_id, [candidate_id], target_id,
                        "fake_generator",  {},   0., "ok",
                        {"final_emission_ordinal": "0", "campaign_scoring_protocol": selected_protocol()},
                        {"pdb_path": str(pdb)})


@pytest.mark.parametrize("interrupt_signal", [signal.SIGTERM, signal.SIGINT],
                         ids=["scheduler_or_scancel_sigterm", "ctrl_c_sigint"])
def test_real_main_pause_keeps_mixed_work_and_resume_does_not_repeat_native(
        bridge, tmp_path, monkeypatch, interrupt_signal):
    original, base_candidate, base_pdb = bridge
    root = tmp_path / "main-archive"
    wave = [replace(base_candidate, candidate_id=f"native-{i}") for i in range(6)]
    config = {**original.config, "total_gpu_h": 48.,
              "completion_policy": "allocation_cutoff",
              "fixed_wave": [to_jsonable(c) for c in wave],
              "evaluator_qualification_report": "fixture-only"}
    config_path = tmp_path / "controller.json"
    config_path.write_text(json.dumps(config))
    target_path = tmp_path / "target.json"
    target_path.write_text(json.dumps(to_jsonable(original.target)))
    monkeypatch.setenv("TREX_EVALUATION_POLICY", "sequence_evaluation_batches")
    monkeypatch.setenv("TREX_TRANCHE_CONFIG", str(config_path))
    records = _slurm_reader(monkeypatch)
    _bind_job(monkeypatch, records, "810001", start=time.time() - 1)
    phase = {"first": True, "signal_sent": False}
    installed = {}
    actual_getsignal = signal.getsignal
    def install(sig, handler):
        previous = installed.get(sig, actual_getsignal(sig))
        installed[sig] = handler
        return previous
    monkeypatch.setattr(controller.signal, "signal", install)
    monkeypatch.setattr(TrancheController, "qualify_evaluator", lambda self, path:
        self.ledger.qualify_evaluator(receipt_sha256=digest("fixture"), healthy=True))
    monkeypatch.setattr(TrancheController, "_verified_evaluation", lambda self, candidate, output:
        (digest(candidate.candidate_id), {"plddt": .95, "i_pae": .1, "binder_scrmsd_ca": .5}))
    monkeypatch.setattr(controller, "_require_foldseek_available", lambda *a, **kw: "/fixture/foldseek")
    monkeypatch.setattr(controller, "_require_p2_runtime_available", lambda **kw: "fixture")
    monkeypatch.setattr(controller, "refresh_progress_checkpoint", lambda *a, **kw:
        ProgressCheckpointResult(last_checkpoint_at=0., latest_state=None, wrote_checkpoint=False))
    def tick(*args, **kwargs):
        assert kwargs.get("evidence_only"), "Fixed qualification must not call a provider."
        return {"evidence": {"state_label": "low_evidence", "n_all_results": 0, "run_su_count": 0}}
    monkeypatch.setattr(controller, "run_live_tick", tick)

    prepared = TrancheController(Archive(root), target=original.target,
                                 target_pdb=original.target_pdb, config=config)
    _begin(prepared)
    prepared.ledger.qualify_evaluator(receipt_sha256=digest("fixture"), healthy=True)
    shapes = [("prior-done", "ASN"), ("prior-pending", "GLN"),
              *[(c.candidate_id, residue) for c, residue in zip(
                  wave, ["TRP", "HIS", "LEU", "SER", "THR", "PHE"])]]
    poses = {}
    for cid, residue in shapes:
        path = tmp_path / (cid + ".pdb")
        write_pdb(path, binder=residue)
        poses[cid] = path
    for cid in ["prior-done", "prior-pending"]:
        candidate = replace(base_candidate, candidate_id=cid)
        prepared.archive.append(candidate)
        prepared.reserve_candidates([candidate], request_id="seed:" + cid)
        prepared.archive.append(_launch_native_record(cid, original.target.target_id, poses[cid]))
        prepared.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
    done_oid = next(oid for oid, row in prepared.ledger.read()["obligations"].items()
                    if row["batch_id"] == "prior-done")
    # Build the original synthetic95/.1/.5 measurement through the current
    # observation writer/parser and ledger annotation, rather than minting SU bins.
    import numpy as np
    from trex.af2_observation import ca_reference, file_sha256, json_sha256, save_observation
    from trex.af2_protocol import protocol_hash, refilter_protocol
    from trex.output_parsers.af2_refilter import parse_af2_refilter_output
    from trex.output_parsers.types import ParserContext
    score = next(c for c in prepared.evaluation_candidates()
                 if c.config_delta["tranche_obligation_id"] == done_oid)
    frozen = prepared.frozen_parent(score)
    score_output = tmp_path / "prior-score"
    score_output.mkdir()
    source = Path(frozen["path"])
    reference = Path(frozen["reference_path"])
    coords, mapping = ca_reference(reference, "A", "B")
    raw = {"plddt": .95, "i_pae": .1, "binder_scrmsd_ca": .5}
    target_length = sum(row["role"] == "target" for row in mapping)
    predicted = coords.copy()
    predicted[target_length:, 2] += raw["binder_scrmsd_ca"]
    prediction = score_output / "prediction.pdb"
    atom_lines = [line for line in reference.read_text().splitlines() if line.startswith("ATOM")]
    prediction.write_text("\n".join(
        line[:30] + f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}" + line[54:]
        for line, xyz in zip(atom_lines, predicted)) + "\nEND\n")
    ref37 = np.zeros((len(coords), 37, 3)); ref37[:, 1] = coords
    pred37 = ref37.copy(); pred37[:, 1] = predicted
    mask = np.zeros((len(coords), 37)); mask[:, 1] = 1
    audit = save_observation(
        aux={"plddt": np.full(len(coords), raw["plddt"]),
             "pae": np.full((len(coords), len(coords)), raw["i_pae"] * 31),
             "atom_positions": pred37},
        inputs={"seq_mask": np.ones(len(coords)),
                "batch": {"all_atom_positions": ref37, "all_atom_mask": mask}},
        target_length=target_length, input_pdb=source, reference_pdb=reference,
        target_chains="A", binder_chain="B", out_dir=score_output,
        native_metrics=raw, prediction_frame="native_target_aligned",
        observation_profile=prepared.observation_profile)
    protocol = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"],
                                 num_recycles=3, use_initial_guess=True)
    identity = {"input_sha256": file_sha256(source), "seed": 0,
                "target_chain": "A", "binder_chain": "B",
                "observation_profile": prepared.observation_profile,
                "metric_reference_sha256": file_sha256(reference),
                "evaluation_policy_sha256": prepared.evaluation_policy.document()["sha256"]}
    provenance = {"weights": {"fixture": "synthetic"}, "runner_files": {"fixture": "synthetic"}}
    report = {"input_pdb": str(source), "target_chain": "A", "binder_chain": "B",
              "metric_audit": audit, "observation_profile": prepared.observation_profile,
              "native_metrics": raw, "metrics": {**raw, "predicted_pdb": str(prediction),
                  "model_names": ["model_1_multimer_v3"]}, "execution_input": identity,
              "scoring_protocol": protocol, "scoring_protocol_sha256": protocol_hash(protocol),
              "prediction_sha256": file_sha256(prediction), "evaluator_provenance": provenance,
              "evaluator_provenance_sha256": json_sha256(provenance),
              "resolved_evaluation_policy": prepared.evaluation_policy.document()}
    for name, body in [("af2_refilter_result.json", report),
                       ("af2_expected_input.json", identity), ("af2_expected_protocol.json", protocol)]:
        (score_output / name).write_text(json.dumps(body))
    parsed = parse_af2_refilter_output(score_output, ParserContext(
        target_id=original.target.target_id, candidate_id=score.candidate_id,
        runtime_bucket_id="fixture", parent_ids=["prior-score", "native:prior-done"],
        parent_result_id="native:prior-done", binder_chain="B", target_chains_csv="A",
        refilter_role=score.refilter_role, evaluation_policy=prepared.evaluation_policy))[0]
    old_canonical = prepared.annotate_result(replace(parsed, result_id="prior-canonical",
        gpu_h=.005, bins={**parsed.bins, "foldseek_su": "old-cluster",
            "campaign_scoring_protocol": "af2_refold"}), score, score_output)
    complete(prepared.ledger, done_oid)
    prepared.archive.append(old_canonical)
    original_rows = {r.result_id: to_jsonable(r) for r in prepared.archive.iter_records(ResultRecord)}
    before_su = sum(h.strict_yield_su for h in _family_signals(
        list(prepared.archive.iter_records(ResultRecord)), spawning_actions={}).values())
    assert before_su == 1
    assert _family_signals(list(prepared.archive.iter_records(ResultRecord)),
                         spawning_actions={})["fake_generator"].strict_yield_su == 1

    started = []
    actual_popen = subprocess.Popen
    actual_run = subprocess.run
    def run(command, *args, **kwargs):
        assert command[0] not in {"sbatch", "srun"}, "Resume must not submit another allocation."
        if command[0] == "sacct":
            return subprocess.CompletedProcess(command, 0, "CANCELLED|\n", "")
        return actual_run(command, *args, **kwargs)
    monkeypatch.setattr(controller.subprocess, "run", run)
    def launch(candidate, **kwargs):
        output = root / "worker_outputs" / candidate.candidate_id
        output.mkdir(parents=True, exist_ok=True)
        from trex.tests.fixtures.event_driven_controller import _record_frozen_runtime
        _record_frozen_runtime(output, candidate)
        proc = actual_popen([sys.executable, "-c", "import time;time.sleep(60)" if phase["first"] else "pass"],
                            start_new_session=True)
        started.append((candidate.candidate_id, candidate.method_family))
        pdb = poses.get(candidate.candidate_id, base_pdb)
        return proc, output, str(pdb), candidate.parent_result_id or "", "A", "B"
    monkeypatch.setattr(controller, "_dispatch_candidate_unchecked", launch)
    def native_parser(output, ctx):
        cid = ctx.parent_ids[0]
        return [_launch_native_record(cid, ctx.target_id, poses[cid])]
    def af2_parser(output, ctx):
        if phase["first"]:
            return []
        return [ResultRecord("L:" + ctx.parent_ids[0], list(ctx.parent_ids), ctx.target_id,
                             "structure_refilter", 
                             {"pLDDT": 95., "iPAE": .1, "binder_scRMSD": .5},   0., "ok",
                             {"evaluation_status": "complete", "canonical_evaluation_class": "strict"},
                             {"pdb_path": str(base_pdb)})]
    monkeypatch.setattr(fake_generator_plugin, "parse_records", native_parser)
    monkeypatch.setattr(controller, "parse_af2_refilter_output", af2_parser)
    real_iteration = controller._TrancheLoop._iteration
    def iteration(loop):
        outcome = real_iteration(loop)
        if phase["first"] and not phase["signal_sent"] and any(s.busy for s in loop.pool):
            assert any(b["dispatch_state"] == "reserved" for b in loop.tranches.ledger.read()["batches"].values())
            phase["signal_sent"] = True
            installed[interrupt_signal](interrupt_signal, None)
        return outcome
    monkeypatch.setattr(controller._TrancheLoop, "_iteration", iteration)
    argv = ["--llm-model", "claude-cli/claude-sonnet-4-5-20250929", "--archive-root", str(root), "--target-constraint", str(target_path),
            "--target-pdb", str(original.target_pdb), "--enabled-families", "fake_generator,structure_refilter",
            "--worker-gpus", "0,1,2,3", "--max-wall-h", "12"]
    paths = RuntimePaths.from_environment({}, default_repo_root=tmp_path)
    loop_config = ControllerLoopConfig(maximum_iterations=1000, poll_interval_seconds=.01,
                                       state_probe_cache_seconds=0.)
    controller.main(argv, runtime_paths=paths, loop_config=loop_config)
    assert phase["signal_sent"]
    paused = TrancheLedger(root).read()
    assert paused["allocation_accounting"]["status"] == "paused"
    assert not paused.get("allocation_closed_at") and not paused.get("scientific_stop_requested")
    reserved_ids = {bid for bid, b in paused["batches"].items() if b["dispatch_state"] == "reserved"}
    assert reserved_ids
    queued_obligations = {oid for oid, o in paused["obligations"].items() if o["status"] == "queued"}
    assert queued_obligations
    assert all(o.get("consumes_attempt") is False for row in paused["obligations"].values()
               for o in row.get("attempts", []) if o.get("failure_class") == "administrative_interrupt")
    partial_native_ids = {cid for cid, family in started if family == "fake_generator"}
    assert partial_native_ids and partial_native_ids.isdisjoint(reserved_ids)
    first_spent = paused["spent_gpu_h"]
    first_launches = {r.launch_id: to_jsonable(r) for r in Archive(root).iter_records(LaunchDecision)}
    records["810001"].update(end=time.time(), state="CANCELLED")
    phase["first"] = False
    _bind_job(monkeypatch, records, "810002")
    controller.main(argv, runtime_paths=paths, loop_config=loop_config)
    resumed = TrancheLedger(root).read()
    assert resumed["spent_gpu_h"] >= first_spent
    assert resumed["total_gpu_h"] == 48.
    allocations = resumed["allocation_accounting"]["allocations"]
    assert len(allocations) == 2  # Initial bind + same-job main did not duplicate the first allocation.
    assert {row["job_id"] for row in allocations.values()} == {"810001", "810002"}
    counts = Counter(cid for cid, family in started if family == "fake_generator")
    assert all(count == 1 for count in counts.values())
    assert reserved_ids <= set(counts)
    assert partial_native_ids <= set(counts)
    restored = {r.result_id: to_jsonable(r) for r in Archive(root).iter_records(ResultRecord)}
    assert all(restored[rid] == raw for rid, raw in original_rows.items())
    assert all(to_jsonable(row) == first_launches[row.launch_id]
               for row in Archive(root).iter_records(LaunchDecision) if row.launch_id in first_launches)
    assert all(resumed["obligations"][oid]["status"] == "complete" for oid in queued_obligations)
    after_su = sum(h.strict_yield_su for h in _family_signals(
        list(Archive(root).iter_records(ResultRecord)), spawning_actions={}).values())
    assert after_su == before_su  # New fixture predictions are not assigned invented SU clusters.


def test_adaptive_pause_preserves_outbox_and_rejects_old_allocation_authority(
        campaign, tmp_path, monkeypatch):
    adapter, evidence = campaign
    records = _slurm_reader(monkeypatch)
    _bind_job(monkeypatch, records, "820001", start=time.time() - 1)
    first_allocation = _begin(adapter)
    evidence = replace(evidence, task_context=runtime.project(
        adapter, replace(evidence, task_context={})))
    assert evidence.task_context["subject_watermark"]["ledger_revision"] >= first_allocation["authority_revision"]
    _, first = built(evidence)
    output, command = _proposed(evidence, first)
    launches, _ = campaign_contract.select_launches(
        evidence, [first], output, slots=1, tick_id="first-selection", fallback_reason=None)
    assert first.candidate_id in apply_actions(adapter, evidence.task_context, output.actions, [first],
        decision_id="first-allocation", selected_launches=launches, candidate_decisions=output.candidate_decisions)
    batch_before = adapter.ledger.read()["batches"][first.candidate_id]
    saved_action = dict(batch_before["approval_action"])
    saved_snapshot = adapter.archive.root / "evidence_snapshots" / (saved_action["snapshot_id"] + ".json")
    snapshot_bytes = saved_snapshot.read_bytes()
    second = replace(first, candidate_id=first.candidate_id + "-new")
    old_output, _ = _proposed(evidence, second)
    old_launches, _ = campaign_contract.select_launches(
        evidence, [second], old_output, slots=1, tick_id="old-late-response", fallback_reason=None)
    accounting.pause(adapter, reason="controller received signal 15")
    paused = adapter.ledger.read()
    assert paused["batches"][first.candidate_id]["dispatch_state"] == "reserved"
    assert not accounting.context_authorized(paused, evidence.task_context["subject_watermark"]["ledger_revision"])
    with pytest.raises(ActionRejected):
        apply_actions(adapter, evidence.task_context, old_output.actions, [second],
            decision_id="late-while-paused", selected_launches=old_launches, candidate_decisions=old_output.candidate_decisions)
    records["820001"].update(end=time.time(), state="CANCELLED")
    _bind_job(monkeypatch, records, "820002")
    next_allocation = _begin(adapter)
    assert next_allocation["authority_revision"] > first_allocation["authority_revision"]
    with pytest.raises(ActionRejected):
        apply_actions(adapter, evidence.task_context, old_output.actions, [second],
            decision_id="late-after-resume", selected_launches=old_launches, candidate_decisions=old_output.candidate_decisions)
    fresh = replace(evidence, task_context=runtime.project(
        adapter, replace(evidence, task_context={})))
    fresh_output, _ = _proposed(fresh, second)
    fresh_launches, _ = campaign_contract.select_launches(
        fresh, [second], fresh_output, slots=1, tick_id="fresh-selection", fallback_reason=None)
    assert second.candidate_id in apply_actions(adapter, fresh.task_context, fresh_output.actions, [second],
        decision_id="fresh-after-resume", selected_launches=fresh_launches, candidate_decisions=fresh_output.candidate_decisions)
    pending = []
    runtime.queue_approved_generation(adapter, pending)
    runtime.queue_approved_generation(adapter, pending)
    assert pending.count(first.candidate_id) == pending.count(second.candidate_id) == 1
    assert adapter.ledger.read()["batches"][first.candidate_id]["approval_action"] == saved_action
    assert saved_snapshot.read_bytes() == snapshot_bytes
    lease_duration = batch_before["lease_expires_at"] - batch_before["lease_set_at"]
    adapter.ledger.dispatch_generation(first.candidate_id, token="resumed-native")
    dispatched = adapter.ledger.read()["batches"][first.candidate_id]
    assert dispatched["lease_queue_shift_s"] >= 0.
    dispatch_time = dispatched["lease_set_at"] + dispatched["lease_queue_shift_s"]
    assert dispatched["lease_expires_at"] - dispatch_time == pytest.approx(lease_duration, abs=1e-6)


def test_main_invalid_reviewed_launch_does_not_freeze_allocation_budget(
        bridge, tmp_path, monkeypatch):
    """Argument rejection must leave the reviewed cumulative budget uninitialized."""
    from trex.execution import production

    original, _, _ = bridge
    root = tmp_path / "invalid-launch"
    config = {**original.config, "completion_policy": "allocation_cutoff"}
    config_path = tmp_path / "controller.json"
    config_path.write_text(json.dumps(config))
    target_path = tmp_path / "target.json"
    target_path.write_text(json.dumps(to_jsonable(original.target)))
    monkeypatch.setenv("TREX_EVALUATION_POLICY", "sequence_evaluation_batches")
    monkeypatch.setenv("TREX_TRANCHE_CONFIG", str(config_path))
    def reject(adapter, args):
        raise ValueError("Controller launch differs from reviewed production resources/model/families")
    def unexpected_begin(*args, **kwargs):
        pytest.fail("Invalid launch cannot establish allocation authority or freeze its budget")
    monkeypatch.setattr(production, "validate_launch", reject)
    monkeypatch.setattr(accounting, "begin", unexpected_begin)
    argv = ["--llm-model", "claude-cli/claude-sonnet-4-5-20250929", "--archive-root", str(root), "--target-constraint", str(target_path),
            "--target-pdb", str(original.target_pdb), "--enabled-families", "fake_generator,structure_refilter",
            "--worker-gpus", "0,1,2,3", "--max-wall-h", "6"]
    paths = RuntimePaths.from_environment({}, default_repo_root=tmp_path)
    with pytest.raises(ValueError, match="differs from reviewed production"):
        controller.main(argv, runtime_paths=paths)
    state = TrancheLedger(root).read()
    assert "allocation_accounting" not in state
    assert state.get("allocation_closed_at") is None


def test_main_startup_failure_preserves_checkpoint_only_round(bridge, tmp_path, monkeypatch):
    """A resumed preflight failure must not reset a checkpoint-only round counter."""
    from trex.schemas import DispatchRecord, EvidenceSummary

    original, _, _ = bridge
    root = tmp_path / "checkpoint-only-resume"
    config = {**original.config, "total_gpu_h": 48.,
              "completion_policy": "allocation_cutoff"}
    config_path = tmp_path / "controller.json"
    config_path.write_text(json.dumps(config))
    target_path = tmp_path / "target.json"
    target_path.write_text(json.dumps(to_jsonable(original.target)))
    monkeypatch.setenv("TREX_EVALUATION_POLICY", "sequence_evaluation_batches")
    monkeypatch.setenv("TREX_TRANCHE_CONFIG", str(config_path))
    records = _slurm_reader(monkeypatch)
    _bind_job(monkeypatch, records, "830001", start=time.time() - 1)
    prepared = TrancheController(Archive(root), target=original.target,
                                 target_pdb=original.target_pdb, config=config)
    bound = _begin(prepared)
    controller._write_stop_checkpoint(prepared.archive, target_id=original.target.target_id,
        round_id=17, elapsed_wall_h=bound["elapsed_wall_h"], maximum_wall_hours=12.,
        worker_gpu_count=4, latest_state=None)
    # The checkpoint is the only high-round owner; no scanned history can mask a reset.
    assert all(not list(prepared.archive.iter_records(cls))
               for cls in (EvidenceSummary, LaunchDecision, DispatchRecord, ResultRecord))
    assert controller._archive_resume_state(prepared.archive, target_id=original.target.target_id)[0] == 17

    def fail_after_begin(adapter, path):
        assert adapter.ledger.read()["allocation_accounting"]["status"] == "active"
        raise RuntimeError("fixture evaluator startup preflight failed")
    monkeypatch.setattr(TrancheController, "qualify_evaluator", fail_after_begin)
    argv = ["--llm-model", "claude-cli/claude-sonnet-4-5-20250929", "--archive-root", str(root), "--target-constraint", str(target_path),
            "--target-pdb", str(original.target_pdb), "--enabled-families", "fake_generator,structure_refilter",
            "--worker-gpus", "0,1,2,3", "--max-wall-h", "12"]
    paths = RuntimePaths.from_environment({}, default_repo_root=tmp_path)
    with pytest.raises(RuntimeError, match="fixture evaluator startup preflight failed"):
        controller.main(argv, runtime_paths=paths)
    state = TrancheLedger(root).read()
    assert state["allocation_accounting"]["status"] == "paused"
    assert state.get("allocation_closed_at") is None
    checkpoint = controller._read_controller_checkpoint(Archive(root))
    assert checkpoint["round_id"] == 17
    resumed_round, _ = controller._archive_resume_state(Archive(root), target_id=original.target.target_id)
    assert resumed_round == 17
    assert controller._tick_sort_value(f"tick{resumed_round + 1:03d}") > 17
