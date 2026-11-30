"""Idle-worker backfill of canonical L through the single tail rule; no model or GPU."""
from trex.decision_rule_profiles import a5x_decision_rules
from types import SimpleNamespace

import pytest

from trex.archive import Archive
from trex.execution.tranche_controller import TrancheController
from trex.execution.tranches import IDLE_BACKFILL, ReservationRejected, TrancheLedger
from trex.identity import digest
from trex.schemas import ResultRecord
from trex.tests.fixtures.sequence_tranches import complete, row


from trex.tests.fixtures.idle_backfill import ledger_with, finished_batch  # noqa: F401


def source_of(ledger, result):
    oid, = result["obligation_ids"]
    return ledger.read()["obligations"][oid]["source_ref"]["local_id"]


def test_highest_strict_rate_ties_to_newest_then_emission_order(tmp_path):
    ledger = ledger_with(tmp_path)
    strict = finished_batch(ledger, "old", 0, strict=1)          # 1/2
    strict |= finished_batch(ledger, "new", 10, strict=1)        # 1/2, approved later
    strict |= finished_batch(ledger, "low", 20, strict=0)        # 0/2
    first = ledger.idle_backfill(strict_receipts=strict)
    assert (first["batch_id"], first["strict_L"], first["complete_L"]) == ("new", 1, 2)
    assert source_of(ledger, first) == "r12"  # the next final of "new" in emission order
    # "new" now owes its backfill L (tail rule), so the next worker takes the next rate.
    assert ledger.idle_backfill(strict_receipts=strict)["batch_id"] == "old"
    assert ledger.idle_backfill(strict_receipts=strict)["batch_id"] == "low"
    revision = ledger.read()["revision"]
    assert ledger.idle_backfill(strict_receipts=strict) is None  # nothing eligible: nothing written
    assert ledger.read()["revision"] == revision
    oid, = first["obligation_ids"]
    complete(ledger, oid)
    again = ledger.idle_backfill(strict_receipts=strict | {oid})  # "new" is now 2/3
    assert again["batch_id"] == "new" and source_of(ledger, again) == "r13"
    obligation = ledger.read()["obligations"][again["obligation_ids"][0]]
    assert obligation["reserved_gpu_h"] == pytest.approx(2 * .01)  # the L retry envelope, as any L


def test_batch_without_completed_L_has_no_rate(tmp_path):
    ledger = ledger_with(tmp_path)
    ledger.reserve_wave(request_id="wave:none", launches=[{
        "candidate_id": "none", "native_cap_gpu_h": .1, "lease_expires_at": 9e9}])
    ledger.offer("none", rows=[row(ledger, n) for n in range(3)])
    ledger.charge_generation("none", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    queued = list(ledger.read()["obligations"])
    ledger.quarantine_and_continue(request_id="q", obligation_ids=queued, evidence_sha256=digest("closed"))
    assert ledger.summary()["batches"]["none"]["unselected_tail"] == 1
    assert TrancheLedger._backfill_choice(ledger.read(), frozenset()) is None
    assert ledger.idle_backfill(strict_receipts=frozenset()) is None


def test_paired_and_ph_blocks_never_backfill(tmp_path):
    ledger = ledger_with(tmp_path)
    finished_batch(ledger, "g", 0)
    state = ledger.read()
    assert TrancheLedger._backfill_choice(state, frozenset())["batch_id"] == "g"
    state["batches"]["g"]["admission_mode"] = "paired_block"  # a pH paired block
    assert TrancheLedger._backfill_choice(state, frozenset()) is None


def test_what_blocks_the_tail_rule_blocks_backfill(tmp_path):
    ledger = ledger_with(tmp_path)
    ledger.reserve_wave(request_id="wave:g", launches=[{
        "candidate_id": "g", "native_cap_gpu_h": .1, "lease_expires_at": 9e9}])
    ledger.offer("g", rows=[row(ledger, n) for n in range(4)])
    assert ledger.idle_backfill(strict_receipts=frozenset()) is None  # this batch's own L not drained
    for oid in list(ledger.read()["obligations"]):
        complete(ledger, oid)
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    choice = lambda: TrancheLedger._backfill_choice(ledger.read(), frozenset())  # noqa: E731
    assert choice()["batch_id"] == "g"
    ledger.reserve_wave(request_id="wave:h", launches=[{
        "candidate_id": "h", "native_cap_gpu_h": .1, "lease_expires_at": 9e9}])
    assert choice() is None  # an approved launch waits for a worker
    ledger.release_unstarted("h", reason="fixture", process_absence="never_dispatched")
    assert choice()["batch_id"] == "g"
    ledger._mutate("fixture_stop", {}, lambda s: s["batches"]["g"].update(stop_requested=True))
    assert choice() is None
    ledger._mutate("fixture_resume", {}, lambda s: s["batches"]["g"].pop("stop_requested"))
    ledger._mutate("fixture_campaign_stop", {}, lambda s: s.update(scientific_stop_requested=True))
    assert choice() is None
    ledger._mutate("fixture_campaign_resume", {}, lambda s: s.pop("scientific_stop_requested"))
    ledger.qualify_evaluator(receipt_sha256=digest("outage"), healthy=False)
    assert choice() is None


def test_budget_refusal_is_respected_and_keeps_the_ph_reservation(tmp_path):
    # Ceiling .135 with .0135 protected for pH: the launch (.1 native + 1 L) fits; after it
    # settles (.105 spent) one more L (.02) fits only if the unused pH reservation were returned.
    ledger = ledger_with(tmp_path, total=.135)
    ledger.configure_ph({"gpu_h": .0135, "cpu_core_h": 1., "total_cpu_core_h": 2., "max_gpu_fraction": .1},
                        L_cpu_threads=1)
    ledger.reserve_wave(request_id="wave:g", launches=[{
        "candidate_id": "g", "native_cap_gpu_h": .1, "lease_expires_at": 9e9, "native_max_outputs": 1}])
    ledger.offer("g", rows=[row(ledger, n) for n in range(3)])
    ledger.charge_generation("g", cumulative_gpu_h=.1, final=True, full_launch_evaluation=a5x_decision_rules())
    complete(ledger, next(iter(ledger.read()["obligations"])))
    before = ledger.read()
    with pytest.raises(ReservationRejected, match="ceiling"):
        ledger.idle_backfill(strict_receipts=frozenset())
    # The controller logs the refusal and admits nothing; it never raises into the loop.
    assert TrancheController.idle_backfill(SimpleNamespace(ledger=ledger, archive=Archive(tmp_path)), 1) == []
    after = ledger.read()
    assert after == before and after.get("ph_reservation_release") is None
    # The same tail requested by the LLM is core work refused only by the pH reservation.
    ledger.evaluate_more("g", request_id="llm-tail", additional_unique=1)
    assert ledger.read()["ph_reservation_release"]["reason"] == "yield_to_core"


def test_admission_is_recorded_as_its_own_kind(tmp_path):
    ledger = ledger_with(tmp_path)
    finished_batch(ledger, "g", 0, finals=6)
    result = ledger.idle_backfill(strict_receipts=frozenset())
    assert result["kind"] == IDLE_BACKFILL and result["request_id"] == "idle_backfill:1"
    state = ledger.read()
    assert state["rounds"][result["round_id"]]["request_id"] == "idle_backfill:1"
    event = ledger.events()[-1]
    assert event["event"] == IDLE_BACKFILL
    assert event["payload"] == {"batch_id": "g", "strict_L": 0, "complete_L": 2, "request_id": "idle_backfill:1"}
    rounds = ledger.summary()["batches"]["g"]["rounds"]
    assert [r["request_id"] for r in rounds] == ["initial:g", "idle_backfill:1"]
    complete(ledger, result["obligation_ids"][0])
    llm = ledger.evaluate_more("g", request_id="llm-tail", additional_unique=1)
    assert ledger.read()["rounds"][llm]["request_id"] == "llm-tail"
    assert ledger.idle_backfill(strict_receipts=frozenset()) is None  # waits: the LLM tail is outstanding
    running = TrancheController.idle_backfill_running(SimpleNamespace(ledger=ledger))
    assert running == set()  # the LLM tail is not a backfill
    for oid, obligation in ledger.read()["obligations"].items():
        if obligation["status"] == "queued":
            complete(ledger, oid)
    again = ledger.idle_backfill(strict_receipts=frozenset())
    assert again["request_id"] == "idle_backfill:3"
    assert TrancheController.idle_backfill_running(SimpleNamespace(ledger=ledger)) == set(again["obligation_ids"])


def test_controller_reads_strict_from_the_archived_L_rows(tmp_path):
    (tmp_path / "ledger").mkdir()
    (tmp_path / "archive").mkdir()
    ledger = ledger_with(tmp_path / "ledger")
    strict = finished_batch(ledger, "a", 0, strict=2)   # 2/2
    strict |= finished_batch(ledger, "b", 10, strict=1)  # 1/2, newer
    archive = Archive(tmp_path / "archive")
    for oid in strict:
        archive.append(ResultRecord(oid, [], "T", "structure_refilter",  {},   .001, "ok",
                                    {"canonical_evaluation_class": "strict"}))
    archive.append(ResultRecord("other", [], "T", "structure_refilter",  {},   .001, "ok",
                                {"canonical_evaluation_class": "valid_nonstrict"}))
    adapter = SimpleNamespace(ledger=ledger, archive=archive)
    admitted = TrancheController.idle_backfill(adapter, 3)
    assert [x["batch_id"] for x in admitted] == ["a", "b"]  # one per free slot; then nothing eligible
    assert [(x["strict_L"], x["complete_L"]) for x in admitted] == [(2, 2), (1, 2)]
    assert TrancheController.idle_backfill(adapter, 0) == []


def test_one_initial_evaluation_then_only_affordable_finals(tmp_path):
    ledger = ledger_with(tmp_path, total=.12, size=1)
    launch = {"candidate_id": "g", "native_cap_gpu_h": .101, "lease_expires_at": 9e9}
    with pytest.raises(ReservationRejected, match="ceiling"):
        ledger.reserve_wave(request_id="too_large", launches=[launch])
    assert not ledger.read()["batches"]
    # Initial generation .10 plus one evaluation and retry at .01 each exactly fit.
    finished_batch(ledger, "g", 0, finals=8)
    state = ledger.read()
    assert len(state["obligations"]) == 1
    assert state["spent_gpu_h"] == pytest.approx(.055)
    assert ledger.admit_deferred_tails() == {}  # Seven further evaluations cannot all fit.
    controller = SimpleNamespace(ledger=ledger, archive=Archive(tmp_path))
    admitted, = TrancheController.idle_backfill(controller, 4)
    assert len(admitted["obligation_ids"]) == 3  # .065 available covers three at .02.
    assert ledger.summary()["batches"]["g"]["unselected_tail"] == 4
    assert TrancheController.idle_backfill(controller, 4) == []


def test_supervisor_tail_queues_eight_then_only_requested_unique_finals(tmp_path):
    ledger = TrancheLedger(tmp_path)
    config = dict(total_gpu_h=48, L_cap_gpu_h=.05, evaluation_tranche_size=8,
                  target_profile_sha256=digest("target"), evaluator_profile_sha256=digest("af2"))
    ledger.initialize(**config, evaluation_tail_policy="supervisor")
    ledger.qualify_evaluator(receipt_sha256=digest("qualified"), healthy=True)
    ledger.reserve_wave(request_id="wave", launches=[{
        "candidate_id": "batch", "native_cap_gpu_h": .1, "lease_expires_at": 9e9}])
    rows = [row(ledger, n) for n in range(12)]
    ledger.offer("batch", rows=rows[:3])
    assert len(ledger.read()["obligations"]) == 3
    ledger.offer("batch", rows=rows)
    ledger.charge_generation("batch", cumulative_gpu_h=.01, final=True)
    state = ledger.read()
    assert len(state["obligations"]) == 8
    assert not state["batches"]["batch"].get("deferred_tail_requests")
    assert ledger.idle_backfill(strict_receipts=frozenset()) is None
    ledger.evaluate_more("batch", request_id="two-more", additional_unique=2)
    ledger.evaluate_more("batch", request_id="two-more", additional_unique=2)
    assert len(ledger.read()["obligations"]) == 10
    from trex.identity import ResumeConfigurationChanged
    with pytest.raises(ResumeConfigurationChanged):
        ledger.initialize(**config)
    assert TrancheLedger(tmp_path).initialize(**config, evaluation_tail_policy="supervisor")["revision"] == ledger.read()["revision"]


def test_supervisor_tail_prompt_uses_the_frozen_rule_for_both_roles():
    from trex.structural_campaign import role_prompt
    for role in ("planner", "supervisor"):
        text = role_prompt(role, 8, campaign_context={"evaluation_state": {"evaluation_tail_policy": "supervisor"}})
        assert "up to 8 unique sequences" in text and "Request evaluate_more" in text
        assert "unique finals automatically" not in text and "evaluates every remaining" not in text
