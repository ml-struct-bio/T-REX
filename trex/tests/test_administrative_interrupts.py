"""An administrative interrupt is charged but never consumes an attempt."""
from types import SimpleNamespace

import pytest

from trex.execution.tranche_controller import EvaluationFailure, classify_evaluation_failure
from trex.execution.tranches import MAX_ATTEMPTS, consumed_attempts
from trex.tests.fixtures.sequence_tranches import complete
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401
from trex.tests.fixtures.tranche_controller_action_failures import fail, one_obligation


def test_shutdown_interrupts_requeue_without_consuming_attempts(tmp_path):
    ledger, (oid,) = one_obligation(tmp_path, threshold=1)
    reserved = ledger.read()["obligations"][oid]["reserved_gpu_h"]
    spent = ledger.read()["spent_gpu_h"]
    for attempt in range(MAX_ATTEMPTS + 2):  # more interrupts than the attempt limit
        fail(ledger, oid, f"stop{attempt}", "administrative_interrupt", reason="controller received signal 15")
        obs = ledger.read()["obligations"][oid]
        assert obs["status"] == "queued" and consumed_attempts(obs) == 0
        assert obs["reserved_gpu_h"] == pytest.approx(reserved)  # the next attempt stays reserved
    state = ledger.read()
    assert state["spent_gpu_h"] == pytest.approx(spent + .001 * (MAX_ATTEMPTS + 2))  # measured cost charged
    assert state["evaluator_health"] == "healthy"  # an interrupt says nothing about the evaluator
    assert all(a["consumes_attempt"] is False for a in state["obligations"][oid]["attempts"])
    complete(ledger, oid)
    assert ledger.read()["obligations"][oid]["status"] == "complete"


def test_real_failures_still_consume_after_an_interrupt(tmp_path):
    ledger, (oid,) = one_obligation(tmp_path, threshold=5)
    fail(ledger, oid, "stop", "administrative_interrupt")
    fail(ledger, oid, "t1", "timeout")
    assert ledger.read()["obligations"][oid]["status"] == "queued"
    fail(ledger, oid, "t2", "timeout")
    obs = ledger.read()["obligations"][oid]
    assert obs["status"] == "incomplete" and obs["terminal_basis"] == "transient_retry_exhausted"
    assert consumed_attempts(obs) == MAX_ATTEMPTS and len(obs["attempts"]) == MAX_ATTEMPTS + 1


@pytest.mark.parametrize("reason, expected", [
    ("allocation_deadline:resource_watch", "administrative_interrupt"),
    ("allocation_deadline:supervision:c1", "administrative_interrupt"),
    ("campaign_drain_deadline", "administrative_interrupt"),
    ("resource_lease_expired:resource_watch", "timeout"),
])
def test_interruption_reasons_are_classified(reason, expected):
    slot = SimpleNamespace(interruption_reason=reason, proc=SimpleNamespace(returncode=-15), out_dir=None)
    assert classify_evaluation_failure(slot, EvaluationFailure("missing_receipt", "no receipt")) == expected


def test_operator_signal_is_administrative(tmp_path):
    slot = SimpleNamespace(interruption_reason="controller received signal 15", out_dir=tmp_path,
                           proc=SimpleNamespace(returncode=-15, poll=lambda: -15))
    assert classify_evaluation_failure(slot, EvaluationFailure("missing_receipt", "no receipt")) ==\
        "administrative_interrupt"


# --------------------------------------------------------------------------- restart path

def _l_lost_at_restart(bridge, tmp_path, monkeypatch, *, return_code):
    """A canonical L attempt recorded running (claimed, acknowledged, dispatch ``started``) when
    the controller restarted; the worker receipt is the controller's last observation of it."""
    from trex import controller as controller_module
    from trex.execution.worker_receipts import observe_worker
    from trex.schemas import DispatchRecord
    from trex.tests.fixtures.tranches_ledger_liveness import dead_process
    from trex.tests.fixtures.tranche_controller import add_final
    adapter, generation, _ = bridge
    add_final(bridge)
    adapter.observe_generation(generation, cumulative_gpu_h=.001, final=True)
    candidate = adapter.evaluation_candidates()[0]
    oid = candidate.config_delta["tranche_obligation_id"]
    adapter.archive.append(candidate)
    adapter.ledger.claim_evaluation(oid, token="a1")
    adapter.ledger.acknowledge_process(oid, token="a1", process=dead_process())
    out = tmp_path / "L_worker"
    out.mkdir()
    observe_worker(SimpleNamespace(cand=candidate, out_dir=out, launched_at=100., tick_id="t1", slot_id=0,
                                   proc=SimpleNamespace(_trex_progress_path=None)), now=136., return_code=return_code)
    adapter.archive.append(DispatchRecord("d1", "t1", candidate.candidate_id, "started", worker_started_at=100.,
                                          output_dir=str(out), worker_slot="0", gpu_id="0"))
    monkeypatch.setattr(controller_module, "_fence_started_dispatch_for_recovery", lambda dispatch: True)
    return controller_module, adapter, candidate, oid, out


def test_attempt_lost_through_a_controller_restart_consumes_no_attempt(bridge, tmp_path, monkeypatch):
    controller_module, adapter, _, oid, _ = _l_lost_at_restart(bridge, tmp_path, monkeypatch, return_code=None)
    controller_module._recover_worker_outputs(adapter.archive, adapter.target, [0])
    obs = adapter.ledger.read()["obligations"][oid]
    assert obs["attempts"][-1]["failure_class"] == "administrative_interrupt"
    assert obs["status"] == "queued" and consumed_attempts(obs) == 0
    assert obs["attempts"][-1]["consumes_attempt"] is False
    assert adapter.ledger.read()["evaluator_health"] == "healthy"


@pytest.mark.parametrize("evidence", ["receipt_exit_code", "watcher_completion_marker"])
def test_worker_that_ended_before_the_restart_keeps_its_failure_class(bridge, tmp_path, monkeypatch, evidence):
    from trex.execution.resource_watch import marker_path
    from trex.execution.worker_accounting import launch_key
    from trex.identity import atomic_json
    controller_module, adapter, candidate, oid, out = _l_lost_at_restart(
        bridge, tmp_path, monkeypatch, return_code=1 if evidence == "receipt_exit_code" else None)
    (out / "worker.log").write_text("RuntimeError: CUDA out of memory\n")
    if evidence == "watcher_completion_marker":
        # The resource watcher (adaptive modes) recorded the process end before the controller stopped.
        adapter.adaptive = True
        slot = SimpleNamespace(cand=candidate, out_dir=out, launched_at=100., tick_id="t1", slot_id=0)
        path = marker_path(adapter, slot)
        path.parent.mkdir(exist_ok=True)
        atomic_json(path, {"schema": "trex.process-completion.v1", "launch_key": launch_key(slot),
                           "candidate_id": candidate.candidate_id, "started_at": 100., "ended_at": 130.,
                           "return_code": 1, "termination_reason": None, "watcher_failure": None})
    controller_module._recover_worker_outputs(adapter.archive, adapter.target, [0])
    obs = adapter.ledger.read()["obligations"][oid]
    assert obs["attempts"][-1]["failure_class"] == "oom"  # the worker's own failure, not the restart
    assert obs["attempts"][-1].get("consumes_attempt", True) is True
    assert obs["status"] == "queued" and consumed_attempts(obs) == 1  # one transient retry left
