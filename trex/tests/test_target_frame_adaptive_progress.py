"""Progress-based timeout extension for adaptive workers; CPU only."""

import json

from dataclasses import replace

from pathlib import Path

from types import SimpleNamespace

from unittest.mock import MagicMock

import pytest

from trex.campaign.runtime.worker import WorkerSlot

from trex.execution.adaptive_progress import (
    AdaptiveTimeoutConfig, ProgressEvidence, adaptive_timeout_decision, read_progress,
)

from trex.execution.worker_supervision import (
    WorkerSupervisionDependencies, supervise_worker_slots, drain_worker_slots,
)

from trex.tests.fixtures.target_frame_adaptive_progress import event  # noqa: F401


def read(tmp_path, events, *, family="complexa_beam", now=5500, config=None, extra=b""):
    path = tmp_path / "trex_progress.jsonl"
    path.write_bytes(b"".join(json.dumps(e).encode() + b"\n" for e in events) + extra)
    return read_progress(path, family=family, candidate_id="c", launched_at=0,
                         now=now, config=config or AdaptiveTimeoutConfig(enabled=True))

def decision(evidence, *, now=5500, config=None, family="complexa_beam", stock="hard-ceiling", deadline=None):
    return adaptive_timeout_decision(
        family=family, stock_reason=stock, ceiling_s=5400, launched_at=0,
        now=now, campaign_deadline=deadline,
        config=config or AdaptiveTimeoutConfig(enabled=True), evidence=evidence,
    )

def test_disabled_is_exact_stock_even_with_progress():
    e = ProgressEvidence(20, 20, 6, 5500)
    for reason in (None, "hard-ceiling", "complexa-no-refinement-progress"):
        assert decision(e, stock=reason, config=AdaptiveTimeoutConfig()).timeout_reason == reason

def test_no_file_no_extension(tmp_path):
    e = read_progress(tmp_path / "absent", family="complexa_beam", candidate_id="c",
                      launched_at=0, now=5500, config=AdaptiveTimeoutConfig(enabled=True))
    assert decision(e).reason == "no_valid_progress"

def test_one_work_allowance_not_per_trial(tmp_path):
    e = read(tmp_path, [event(5200+i, trial=str(i), plddt=70-i*.01) for i in range(100)])
    assert e.valid_observations == 100 and e.improvement_credits == 0
    d = decision(e)
    assert d.timeout_reason is None and d.extension_s == 1800
    assert decision(e, now=7200).timeout_reason == "hard-ceiling"

def test_stale_exact_boundary_and_frozen_poll_no_renewal(tmp_path):
    e = read(tmp_path, [event(4300)])
    assert decision(e, now=5499).timeout_reason is None
    assert decision(e, now=5500).timeout_reason == "hard-ceiling"
    assert decision(e, now=5500) == decision(e, now=5500)

def test_comparable_pareto_material_minimum_observations(tmp_path):
    e = read(tmp_path, [event(5000), event(5120, trial="b", plddt=71),
                        event(5240, trial="c", plddt=72)])
    assert e.improvement_credits == 1
    assert decision(e).extension_s == 2400

def test_regression_or_tradeoff_does_not_earn_metric_credit(tmp_path):
    e = read(tmp_path, [event(5000), event(5120, trial="b", plddt=72, ipae=.3),
                        event(5240, trial="c", plddt=73, rmsd=4)])
    assert e.improvement_credits == 0

def test_different_protocols_cannot_mix_maxima(tmp_path):
    e = read(tmp_path, [event(5000), event(5120, trial="b", protocol="q", plddt=99),
                        event(5240, trial="c", protocol="r", plddt=100)])
    assert e.improvement_credits == 0

def test_hysteresis_interval_and_credit_cap(tmp_path):
    cfg = replace(AdaptiveTimeoutConfig(enabled=True), max_improvement_credits=2)
    e = read(tmp_path, [event(100+i*120, trial=str(i), plddt=50+i) for i in range(20)], config=cfg)
    assert e.improvement_credits == 2
    small = read(tmp_path, [event(5000+i*120, trial=str(i), plddt=70+i*.1) for i in range(4)])
    assert small.improvement_credits == 0

def test_legacy_trial_limit_does_not_hide_new_work_and_duplicates_stay_deduplicated(tmp_path):
    cfg = replace(AdaptiveTimeoutConfig(enabled=True), max_trials=2)
    e = read(tmp_path, [event(), event(), event(5301, trial="b"), event(5302, trial="c")], config=cfg)
    assert e.valid_observations == 3 and e.trials == 3
    assert e.last_work_at == 5302

def test_more_than_256_finite_trials_keep_progress_fresh(tmp_path):
    e = read(tmp_path, [event(i * 10, trial=str(i)) for i in range(1, 401)], now=4000)
    assert e.valid_observations == 400 and e.rejected_events == 0
    assert e.last_work_at == 4000

@pytest.mark.parametrize("patch", [
    {"canonical_metrics": {}}, {"canonical_metrics": {"reward": 0}},
    {"canonical_metrics": {"pLDDT": float("nan"), "iPAE": .2, "binder_scRMSD": 2}},
    {"canonical_metrics": {"pLDDT": 80, "iPAE": float("inf"), "binder_scRMSD": 2}},
    {"canonical_metrics": {"pLDDT": 101, "iPAE": .2, "binder_scRMSD": 2}},
    {"canonical_metrics": {"pLDDT": 80, "iPAE": 5, "binder_scRMSD": 2}},
    {"canonical_metrics": {"pLDDT": 80, "iPAE": .2}},
    {"event": "heartbeat"}, {"phase": "compile"}, {"candidate_id": "other"},
    {"completed_work": True}, {"completed_work": 0}, {"timestamp": -5},
    {"timestamp": 5501}, {"schema_version": 2},
])
def test_invalid_scores_or_nonwork_never_extend(tmp_path, patch):
    e = read(tmp_path, [event() | patch])
    assert e.valid_observations == 0
    assert decision(e).timeout_reason == "hard-ceiling"

def test_plugin_native_two_metrics_valid_but_not_su(tmp_path):
    row = event()
    del row["canonical_metrics"]["binder_scRMSD"]
    row["diagnostic_only"] = True
    e = read(tmp_path, [row], family="fake_generator")
    assert e.valid_observations == 1

def test_error_after_valid_work_denies_extension(tmp_path):
    e = read(tmp_path, [event(), {"schema_version": 1, "event": "error", "timestamp": 5400, "candidate_id": "c"}])
    assert e.error_seen
    assert decision(e).reason == "error_no_extension"

def test_missing_candidate_identity_earns_no_progress(tmp_path):
    row = event()
    del row["candidate_id"]
    e = read(tmp_path, [row])
    assert e.valid_observations == 0 and e.rejected_events == 1
    assert decision(e).timeout_reason == "hard-ceiling"

def test_actual_private_complexa_producer_consumer_contract(tmp_path, monkeypatch):
    import importlib.util
    source = Path(__file__).resolve().parents[2] / "trex/data/external/helpers/evaluation_events.py"
    spec = importlib.util.spec_from_file_location("campaign_progress_contract", source)
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    path = tmp_path / "trex_progress.jsonl"
    monkeypatch.setenv("TREX_AF2_PROGRESS_JSONL", str(path))
    monkeypatch.setenv("TREX_AF2_PROGRESS_PROTOCOL_ID", "real-producer-protocol")
    monkeypatch.setenv("TREX_CANDIDATE_ID", "c")
    monkeypatch.setattr(producer.time, "time", lambda:5300)
    producer.emit_af2_event(tmp_path / "synthetic_fixture_not_binder.pdb", result={
        "reward": {"plddt_log": .8, "i_pae": .2, "rmsd": 2}, "total_reward": 0})
    e = read_progress(path, family="complexa_best_of_n", candidate_id="c",
                      launched_at=0, now=5500, config=AdaptiveTimeoutConfig(enabled=True))
    assert e.valid_observations == 1 and not e.error_seen
    assert decision(e).timeout_reason is None

def test_partial_line_waits_for_completion_and_bad_line_is_ignored(tmp_path):
    e = read(tmp_path, [event()], extra=b'bad json\n{"schema_version":1')
    assert e.valid_observations == 1 and e.rejected_events == 1

def test_timestamp_regression_cannot_renew_stale(tmp_path):
    e = read(tmp_path, [event(5300), event(5200, trial="b")])
    assert e.valid_observations == 1 and e.last_work_at == 5300

def test_absolute_and_campaign_deadlines_override_progress():
    e = ProgressEvidence(100, 100, 6, 10800)
    assert decision(e, now=10800).timeout_reason == "adaptive-absolute-deadline"
    assert decision(e, now=5600, deadline=5600).timeout_reason == "adaptive-absolute-deadline"

def test_unrelated_method_keeps_stock_policy():
    assert decision(ProgressEvidence(), family="boltzgen", stock=None, now=999999).timeout_reason is None

def test_environment_default_and_bounded_validation(monkeypatch):
    monkeypatch.delenv("TREX_ADAPTIVE_TIMEOUT", raising=False)
    assert not AdaptiveTimeoutConfig.from_environment().enabled
    monkeypatch.setenv("TREX_ADAPTIVE_TIMEOUT", "1")
    assert AdaptiveTimeoutConfig.from_environment().enabled
    for bad in ("nan", "inf", "-1", "999999"):
        monkeypatch.setenv("TREX_ADAPTIVE_MAX_EXTENSION_S", bad)
        with pytest.raises(ValueError):
            AdaptiveTimeoutConfig.from_environment()

def test_supervision_durable_audit_extension_then_stale(tmp_path):
    read(tmp_path, [event()])
    slot = WorkerSlot(slot_id=0, gpu_id="0", out_dir=tmp_path, launched_at=0,
                      cand=SimpleNamespace(method_family="complexa_beam", candidate_id="c"),
                      proc=SimpleNamespace(poll=lambda: None, _trex_progress_protocol_id="p"))
    deps = WorkerSupervisionDependencies(
        parse_worker_output=MagicMock(return_value=0), record_parse_failure=MagicMock(),
        parse_incremental_output=MagicMock(return_value=0),
        resolve_hard_ceiling_seconds=lambda _:5400,
        terminate_worker_process=MagicMock())
    kwargs = dict(archive=object(), target=SimpleNamespace(target_id="t"), auto_chain_sequence=[0],
                  dependencies=deps, adaptive_config=AdaptiveTimeoutConfig(enabled=True))
    assert supervise_worker_slots([slot], clock=lambda:5500, **kwargs).timed_out_workers == 0
    assert slot.busy
    audit = (tmp_path / "trex_timeout_decisions.jsonl").read_text()
    assert '"su_credit": 0' in audit and '"max_extension_s": 5400.0' in audit
    supervise_worker_slots([slot], clock=lambda:5500, **kwargs)
    assert (tmp_path / "trex_timeout_decisions.jsonl").read_text() == audit
    assert supervise_worker_slots([slot], clock=lambda:6500, **kwargs).timed_out_workers == 1
    assert not slot.busy
    deps.terminate_worker_process.assert_called_once()

def test_complexa_split_native_output_and_worker_progress_directories(tmp_path):
    workdir = tmp_path / "worker_outputs"
    workdir.mkdir()
    native = tmp_path / "native_inference_not_created_yet"
    read(workdir, [event()])
    proc = SimpleNamespace(poll=lambda: None, _trex_progress_protocol_id="p", _trex_progress_path=workdir / "trex_progress.jsonl")
    slot = WorkerSlot(0, "0", proc=proc, out_dir=native, launched_at=0,
                      cand=SimpleNamespace(method_family="complexa_beam", candidate_id="c"))
    deps = WorkerSupervisionDependencies(MagicMock(return_value=0), MagicMock(), MagicMock(),
                                        lambda _:5400, MagicMock())
    report = supervise_worker_slots([slot], archive=object(), target=object(), auto_chain_sequence=[0],
                                    dependencies=deps, clock=lambda:5500,
                                    adaptive_config=AdaptiveTimeoutConfig(enabled=True))
    assert report.timed_out_workers == 0 and slot.busy
    assert not native.exists()
    assert (workdir / "trex_timeout_decisions.jsonl").exists()

def test_drain_has_shared_deadline_when_requested():
    waits = []
    proc = SimpleNamespace(poll=lambda:None, wait=lambda timeout: waits.append(timeout) or 0)
    slots = [WorkerSlot(i,str(i),proc=proc,cand=SimpleNamespace(method_family="complexa_beam")) for i in range(2)]
    deps = WorkerSupervisionDependencies(MagicMock(return_value=0),MagicMock(),MagicMock(),MagicMock(),MagicMock(),MagicMock())
    drain_worker_slots(slots, grace_seconds_per_slot=600, archive=object(), target=object(),
                       auto_chain_sequence=[0], dependencies=deps, clock=lambda:100, campaign_deadline=110)
    assert waits == [10, 10]
