"""Refinement progress, recorded AF2 protocols, execution history, checkpoints and refinement filters."""
import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import controller
from trex.af2_protocol import refilter_protocol, protocol_hash
from trex.archive import Archive
from trex.backends.complexa import phase_workload
from trex.evidence_reducer import _record_advisory_scores
from trex.execution.adaptive_progress import AdaptiveTimeoutConfig
from trex.execution.worker_supervision import _complexa_refinement_progress, supervise_worker_slots
from trex.output_parsers.af2_refilter import parse_af2_refilter_output
from trex.output_parsers.types import ParserContext
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.tests.fixtures.worker_supervision import _worker_slot, _dependencies, FakeProcess
from trex.tests.fixtures.af2_refilter_strict_basis import _write_report, _ctx
from trex.tick.archive_snapshot import build_work_records


@pytest.mark.parametrize("line", [
    "Refined sample 1/8 in sequence_hallucination.py:326\n   4967.3s\n",
    "Refined sample 1/12   sequence_hallucination.py:326\n   in 4932.7s\n",
    "\x1b[32mRefined sample 1/12\x1b[0m   sequence_hallucination.py:326\n   in 4932.7s\n",
])
def test_rich_completed_refinement_survives_supervision(tmp_path, line):
    (tmp_path / "worker.log").write_text(line)
    assert _complexa_refinement_progress(tmp_path) == 1
    proc = FakeProcess(return_code=None)
    proc._trex_progress_path = tmp_path / "events.jsonl"
    proc._trex_progress_protocol_id = "fixture"
    slot = _worker_slot("complexa_best_of_n", proc, launched_at=100)
    slot.out_dir = tmp_path
    deps = _dependencies(hard_ceiling_seconds=5400)
    supervise_worker_slots([slot], archive=Archive(tmp_path / "archive"),
        target=SimpleNamespace(target_id="fixture"), auto_chain_sequence=[0],
        dependencies=deps, clock=lambda: 5501, campaign_deadline=20000,
        adaptive_config=AdaptiveTimeoutConfig(enabled=True))
    assert not deps.terminate_worker_process.called


@pytest.mark.parametrize("line", ["Refined sample 1/", "Refined sample 1/12", "Refined sample 0/12 in 0s\n",
    "Refined sample 13/12 in 1s\n", "Refinement failed for sample 1/12 after 10s\n", "Sample 1/12 - Stage 2\n"])
def test_incomplete_failed_or_invalid_marker_is_not_progress(tmp_path, line):
    (tmp_path / "worker.log").write_text(line)
    assert _complexa_refinement_progress(tmp_path) is None




@pytest.mark.native_library  # protocol/identity checks of the unaudited AF2 parser path incl. af2_legacy_refold (native_af2 only)
@pytest.mark.parametrize("damage", ["none", "missing_file", "malformed_file", "null_file", "missing_identity", "missing_prediction_hash", "changed_prediction"])
@pytest.mark.parametrize("profile_id", ["af2_legacy_refold", "af2_refold"])
def test_recorded_protocol_always_requires_input_and_prediction(tmp_path, monkeypatch, damage, profile_id):
    monkeypatch.setenv("TREX_AF2_PROTOCOL", profile_id)
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "native_af2")
    out = _write_report(tmp_path, model_names=["model_1_multimer_v3"])
    path = out / "af2_refilter_result.json"
    report = json.loads(path.read_text())
    profile = refilter_protocol(profile_id, model_names=["model_1_multimer_v3"], num_recycles=3, use_initial_guess=True)
    prediction = out / "pred.pdb"
    identity = dict(input_sha256=hashlib.sha256((out / "input.pdb").read_bytes()).hexdigest(), seed=42, target_chain="A", binder_chain="B")
    report.update(scoring_protocol=profile, scoring_protocol_sha256=protocol_hash(profile), execution_input=identity,
                  prediction_sha256=hashlib.sha256(prediction.read_bytes()).hexdigest())
    (out / "af2_expected_protocol.json").write_text(json.dumps(profile))
    expected = out / "af2_expected_input.json"
    expected.write_text(json.dumps(identity))
    if damage == "missing_file": expected.unlink()
    if damage == "malformed_file": expected.write_text("{")
    if damage == "null_file": expected.write_text("null")
    if damage == "missing_identity": report.pop("execution_input")
    if damage == "missing_prediction_hash": report.pop("prediction_sha256")
    if damage == "changed_prediction": prediction.write_text("changed")
    path.write_text(json.dumps(report))
    result = parse_af2_refilter_output(out, _ctx(CANONICAL_SCORE_CONVERSION))[0]
    assert (result.bins["scoring_protocol_status"] == "verified") == (damage == "none")
    assert ("pLDDT" in result.metrics) == (damage == "none")


def test_execution_history_includes_running_config_without_results(tmp_path, monkeypatch):
    # The formatter preserves the single work_records owner and its exact execution settings.
    monkeypatch.setenv("TREX_POLICY_MODE", "task_portfolio")
    config = {"refinement_algorithm": "sequence_hallucination", "nsamples": 4, "replicas": 4, "filter_samples_limit": 4}
    action = SimpleNamespace(candidate_id="c", method_family="complexa_best_of_n", config_delta=config)
    dispatch = SimpleNamespace(candidate_id="c", dispatch_id="d", status="started", progress_path=str(tmp_path / "events.jsonl"),
        worker_started_at=100, worker_slot="0", tick_id="T", output_dir=str(tmp_path))
    from trex.execution.worker_accounting import dispatch_launch_key
    (tmp_path / "launch_configuration.json").write_text(json.dumps(dict(candidate_id="c", worker_launch_key=dispatch_launch_key(dispatch), effective_config={**config, "batch_size": 4})))
    receipt = dict(candidate_id="c", dispatch_record={"dispatch_id": "d"}, started_at=100, observed_at=200, return_code=None)
    (tmp_path / "trex_worker_state.json").write_text(json.dumps(receipt))
    history = build_work_records([action], [dispatch], now=210)
    assert history["entries"][0]["state"] == "running_at_last_observation"
    assert history["entries"][0]["effective_config"]["refinement_algorithm"] == "sequence_hallucination"
    assert build_work_records([action], [dispatch], now=400)["entries"][0]["state"] == "started_completion_unknown"
    receipt["return_code"] = 1
    (tmp_path / "trex_worker_state.json").write_text(json.dumps(receipt))
    assert build_work_records([action], [dispatch], now=210)["entries"][0]["state"] == "failed"
    history = build_work_records([action, action], [], selected_candidate_ids=[action.candidate_id])
    assert history["omitted_actions"] == 1 and history["entries"][0]["state"] == "proposed"


def load_checkpoint_helper():
    path = Path(__file__).parents[1] / "data/external/helpers/refinement_checkpoints.py"
    spec = importlib.util.spec_from_file_location("checkpoint_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checkpoint_is_atomic_idempotent_and_never_scoreable(tmp_path, monkeypatch):
    from trex.execution.refinement_recovery import checkpoint_evidence
    helper = load_checkpoint_helper()
    monkeypatch.setenv("TREX_AF2_PROGRESS_JSONL", str(tmp_path / "events.jsonl"))
    monkeypatch.setenv("TREX_CANDIDATE_ID", "c")
    monkeypatch.setenv("TREX_AF2_PROGRESS_PROTOCOL_ID", "p")
    source, refined = tmp_path / "source.pdb", tmp_path / "refined.pdb"
    source.write_text("input fixture")
    refined.write_text("completed fixture")
    directory = helper.begin_refinement(2)
    helper.persist_completed_sample(directory, 0, source, refined)
    helper.persist_completed_sample(directory, 0, source, refined)
    proc = SimpleNamespace(_trex_progress_path=tmp_path / "events.jsonl", _trex_progress_protocol_id="p")
    slot = SimpleNamespace(cand=SimpleNamespace(candidate_id="c"), proc=proc, launched_at=0)
    bins, artifacts = checkpoint_evidence(slot)
    assert bins["completed_refinement_checkpoints"] == "1"
    rows = json.loads(artifacts["refinement_checkpoint_manifests"])
    assert json.loads(Path(rows[0]["manifest"]).read_text())["su_eligible"] is False
    refined.write_text("different")
    with pytest.raises(ValueError, match="Conflicting"):
        helper.persist_completed_sample(directory, 0, source, refined)
    Path(rows[0]["artifact"]).write_text("corrupt")
    assert checkpoint_evidence(slot) == ({}, {})


def test_learned_phase_gap_is_restart_safe_and_bounded(tmp_path, monkeypatch):
    from trex.execution.refinement_recovery import checkpoint_progress
    from trex.campaign.runtime.timeouts import worker_timeout_reason
    helper = load_checkpoint_helper()
    monkeypatch.setenv("TREX_AF2_PROGRESS_JSONL", str(tmp_path / "events.jsonl"))
    monkeypatch.setenv("TREX_CANDIDATE_ID", "c")
    monkeypatch.setenv("TREX_AF2_PROGRESS_PROTOCOL_ID", "p")
    monkeypatch.setattr(helper.time, "time", lambda: 100)
    directory = helper.begin_refinement(2)
    source = tmp_path / "input.pdb"
    source.write_text("fixture")
    monkeypatch.setattr(helper.time, "time", lambda: 5100)
    helper.persist_completed_sample(directory, 0, source, source)
    slot = SimpleNamespace(cand=SimpleNamespace(candidate_id="c"), launched_at=100,
        proc=SimpleNamespace(_trex_progress_path=tmp_path / "events.jsonl", _trex_progress_protocol_id="p"))
    assert checkpoint_progress(slot, now=9000, ceiling_s=5400) == (1, 5100, 5400)
    # Re-reading the same completion preserves its timestamp; no fresh lease.
    assert checkpoint_progress(slot, now=10501, ceiling_s=5400) == (1, 5100, 5400)
    kwargs = dict(ceiling_s=5400, progress_count=1, prev_yield_n=1, last_yield_at=5100, refinement_progress_window_s=5400,
                  complexa_refinement_extension=True)  # explicit opt-in
    assert worker_timeout_reason("complexa_beam", elapsed_slot_s=8900, now_t=9000, **kwargs)[0] is None
    assert worker_timeout_reason("complexa_beam", elapsed_slot_s=10401, now_t=10501, **kwargs)[0] == "complexa-no-refinement-progress"
    assert worker_timeout_reason("complexa_beam", elapsed_slot_s=10801, now_t=10901, **kwargs)[0] == "complexa-refinement-max-extension"
    slot.proc._trex_progress_protocol_id = "wrong"
    assert checkpoint_progress(slot, now=9000, ceiling_s=5400) is None




@pytest.mark.parametrize("family,key", [("complexa_best_of_n", "replicas"), ("complexa_beam", "beam_width"), ("complexa_fk_steering", "beam_width")])
def test_filter_does_not_cap_refinement_work(family, key):
    work = phase_workload(family, {"nsamples": 4, key: 4, "refinement_algorithm": "sequence_hallucination", "filter_samples_limit": 4})
    assert work["refinement_finalists"] == 16
    assert work["filter_samples_limit"] == 4
    assert phase_workload(family, {"n_greedy_iters": 1})["refinement_enabled"]
    assert phase_workload(family, {"n_greedy_iters": 1})["refinement_finalists"] is None
