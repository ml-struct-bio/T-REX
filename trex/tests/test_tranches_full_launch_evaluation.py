"""Full-launch evaluation: every unique final of a closed launch owes one canonical L.

The first round keeps the tranche quota; the remaining unselected finals are one automatic
deferred tail request, admitted once the batch's L drains. No model or GPU."""
from trex.decision_rule_profiles import a5x_decision_rules
from trex.execution.tranches import FULL_LAUNCH
from trex.tests.fixtures.idle_backfill import finished_batch, ledger_with


def requests(ledger, bid):
    return ledger.read()["batches"][bid].get("deferred_tail_requests", [])


def test_closed_launch_owes_every_unique_final(tmp_path):
    ledger = ledger_with(tmp_path)  # tranche size 2
    finished_batch(ledger, "g", 0, finals=5)  # first round: 2 admitted and completed
    waiting, = requests(ledger, "g")
    assert (waiting["request_id"], waiting["kind"], waiting["requested"]) == (f"{FULL_LAUNCH}:g", "count", 3)
    outcome = ledger.admit_deferred_tails()[f"{FULL_LAUNCH}:g"]
    assert (outcome["status"], outcome["admitted"]) == ("admitted", 3)
    assert ledger.summary()["batches"]["g"]["unselected_tail"] == 0
    assert requests(ledger, "g") == []


def test_tail_waits_for_the_first_round(tmp_path):
    ledger = ledger_with(tmp_path)
    ledger.reserve_wave(request_id="wave:g", launches=[{
        "candidate_id": "g", "native_cap_gpu_h": .1, "lease_expires_at": 9e9}])
    from trex.tests.fixtures.sequence_tranches import row
    ledger.offer("g", rows=[row(ledger, n) for n in range(4)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    assert len(requests(ledger, "g")) == 1
    assert ledger.admit_deferred_tails() == {}  # first-round L still queued: keeps waiting
    assert len(requests(ledger, "g")) == 1


def test_no_request_when_every_final_is_already_admitted(tmp_path):
    ledger = ledger_with(tmp_path)
    finished_batch(ledger, "g", 0, finals=2)
    assert requests(ledger, "g") == []


def test_final_charge_replay_registers_one_request(tmp_path):
    ledger = ledger_with(tmp_path)
    finished_batch(ledger, "g", 0, finals=4)
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())  # identical replay
    assert [r["request_id"] for r in requests(ledger, "g")] == [f"{FULL_LAUNCH}:g"]


def test_structural_prompts_no_longer_offer_tail_versus_generation():
    from trex.campaign_contract import system_prompt
    for role in ("planner", "supervisor"):
        text = system_prompt(role)
        assert "Compare evaluating the retained tail" not in text
        assert "The controller evaluates every remaining\nunique final;" in text
        assert "admits its remaining\nunique finals automatically" in text


def test_outside_shared_rules_the_tail_stays_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    ledger = ledger_with(tmp_path)
    finished_batch(ledger, "g", 0, finals=5)
    assert requests(ledger, "g") == []
    assert ledger.summary()["batches"]["g"]["unselected_tail"] == 3
