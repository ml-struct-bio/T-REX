"""Opt-in measured evaluation reservation: launch first, reserve evaluation from measured cost."""
import json
from types import SimpleNamespace

import pytest

from trex.decision_rule_profiles import a5x_decision_rules
from trex.execution import tranches as T
from trex.execution.tranches import L_RESERVE_MIN_ATTEMPTS, L_attempt_reserve, TrancheLedger
from trex.identity import digest
from trex.tests.fixtures.sequence_tranches import complete, drain, make_ledger, reserve, row


def measured_ledger(tmp_path, total=10.):
    ledger = TrancheLedger(tmp_path)
    ledger.initialize(total_gpu_h=total, L_cap_gpu_h=.01, evaluation_reservation="measured",
                      target_profile_sha256=digest("target"), evaluator_profile_sha256=digest("L"))
    ledger.qualify_evaluator(receipt_sha256=digest("qualification"), healthy=True)
    return ledger


def launch(ledger, bid, n_rows, *, first=0):
    reserve(ledger, bid)
    ledger.offer(bid, rows=[row(ledger, first + n) for n in range(n_rows)])
    ledger.charge_generation(bid, cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())


def test_default_ledger_is_unchanged(tmp_path):
    ledger = make_ledger(tmp_path)
    launch(ledger, "g", 4)
    state = ledger.read()
    assert "L_reservation" not in state and "evaluation_reservation" not in ledger.summary()
    assert all("attempt_reserve_gpu_h" not in o and o["reserved_gpu_h"] == pytest.approx(.02)
               for o in state["obligations"].values())


def test_nothing_is_reserved_for_evaluation_before_it_is_measured(tmp_path):
    # Cap mode refuses this wave (.1 native + .32 worst-case L > .4, see
    # test_atomic_wave_budget_and_frozen_resume_config); measured mode only holds the native lease.
    ledger = measured_ledger(tmp_path, total=.4)
    reserve(ledger)
    assert ledger.summary()["reserved_gpu_h"] == pytest.approx(.1)
    assert ledger.summary()["evaluation_reservation"]["attempt_reserve_gpu_h"] == 0.


def test_after_enough_attempts_the_reservation_is_their_measured_quantile(tmp_path):
    ledger = measured_ledger(tmp_path)
    launch(ledger, "g", L_RESERVE_MIN_ATTEMPTS - 1)
    drain(ledger)  # each attempt charges .005 (fixture)
    assert L_attempt_reserve(ledger.read()) == 0.
    launch(ledger, "h", 1, first=100)
    drain(ledger)
    view = ledger.summary()["evaluation_reservation"]
    assert view["measured_attempts"] == L_RESERVE_MIN_ATTEMPTS
    assert view["attempt_reserve_gpu_h"] == pytest.approx(.005)
    # A new launch reserves its native lease plus 16 sequences x 2 attempts x .005.
    reserve(ledger, "k")
    assert ledger.summary()["reserved_gpu_h"] == pytest.approx(.1 + 16 * 2 * .005)
    launch_rows = [row(ledger, 200 + n) for n in range(3)]
    ledger.offer("k", rows=launch_rows)
    ledger.charge_generation("k", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    admitted = [o for o in ledger.read()["obligations"].values() if o["batch_id"] == "k"]
    assert admitted and all(o["attempt_reserve_gpu_h"] == pytest.approx(.005)
                            and o["reserved_gpu_h"] == pytest.approx(.01) for o in admitted)


def test_a_charge_above_the_reservation_is_recorded_as_excess_not_rejected(tmp_path):
    ledger = measured_ledger(tmp_path, total=.2)
    launch(ledger, "g", 2)
    drain(ledger)  # reserved 0 per attempt, charged .005 each
    summary = ledger.summary()
    assert summary["spent_gpu_h"] == pytest.approx(.05 + 2 * .005)
    assert summary["overrun_excess"]["gpu_h"] == pytest.approx(2 * .005)
    assert summary["lease_overruns"] == {}  # below the .01 attempt cap: no overrun record


@pytest.mark.parametrize("stored_rate", [True, False])
def test_settlement_cannot_reprice_an_existing_open_round(tmp_path, stored_rate):
    ledger = measured_ledger(tmp_path, total=.25)
    launch(ledger, "initial", 8)
    obligations = list(ledger.read()["obligations"])
    for oid in obligations[:-1]:
        complete(ledger, oid)
    reserve(ledger, "open")
    rid = ledger.read()["batches"]["open"]["round_ids"][0]
    if not stored_rate:
        # State written before open rounds recorded their committed price.
        state = T.load_state(tmp_path)
        del state["rounds"][rid]["attempt_reserve_gpu_h"]
        ledger.path.write_text(json.dumps(state))
    ledger = TrancheLedger(tmp_path)
    complete(ledger, obligations[-1])
    summary = ledger.summary()
    assert summary["spent_gpu_h"] == pytest.approx(.09)
    assert summary["evaluation_reservation"]["attempt_reserve_gpu_h"] == pytest.approx(.005)
    assert summary["reserved_gpu_h"] == pytest.approx(.1)
    ledger.offer("open", rows=[row(ledger, 20)])
    ledger.charge_generation("open", cumulative_gpu_h=.05, final=True,
                             full_launch_evaluation=a5x_decision_rules())
    state = ledger.read()
    oid, = state["rounds"][rid]["admitted"]
    assert state["obligations"][oid]["reserved_gpu_h"] == 0.
    reserve(ledger, "next", native_max_outputs=1)
    assert ledger.summary()["reserved_gpu_h"] == pytest.approx(.11)


@pytest.mark.parametrize("build_ledger,expected", [(measured_ledger, 0.), (make_ledger, .02)])
def test_explicit_canonical_request_reports_its_ledger_reservation(tmp_path, build_ledger, expected):
    from trex.observations.requests import _canonical
    ledger = build_ledger(tmp_path)
    reserve(ledger, native_max_outputs=1)
    ledger.offer("g", rows=[row(ledger, 0), row(ledger, 1)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=False)
    drain(ledger)
    state = ledger.read()
    batch = state["batches"]["g"]
    tail = next(row_ for row_ in batch["final_rows"] if row_["selection"] == "not_selected")
    item = {"protocol_id": "canonical_af2_target_aligned", "request_id": "one"}
    reply = _canonical(SimpleNamespace(), state, batch, tail, item, {}, "decision")
    assert reply["reserved_gpu_h"] == state["obligations"][reply["obligation_id"]]["reserved_gpu_h"] == expected


def test_the_mode_is_frozen_on_resume(tmp_path):
    measured_ledger(tmp_path)
    with pytest.raises(ValueError, match="frozen"):
        TrancheLedger(tmp_path).initialize(total_gpu_h=10., L_cap_gpu_h=.01, target_profile_sha256=digest("target"),
                                           evaluator_profile_sha256=digest("L"))
    with pytest.raises(ValueError, match="Unknown evaluation_reservation"):
        TrancheLedger(tmp_path / "other").initialize(
            total_gpu_h=10., L_cap_gpu_h=.01, evaluation_reservation="optimistic",
            target_profile_sha256=digest("target"), evaluator_profile_sha256=digest("L"))
