"""Idle fill: a free worker with nothing queued takes a copy of a recent productive generation setup."""
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex.execution import campaign_runtime as runtime
from trex.execution import idle_fill
from trex.execution.active_work import project as active_work
from trex.execution.idle_fill import (BASE_COPIES, COPIES_PER_COPY_FOUNDER, WINDOW_S, copy_kind, eligible_setups,
                                      setup_key, try_idle_fill)
from trex.execution.su_repeat import Discovery, _Publications, record_su_publication, try_su_repeat
from trex.schemas import EvidenceSummary, to_jsonable
from trex.tests.fixtures.campaign_control import action, bridge, built, campaign, launch  # noqa: F401
from trex.tests.test_su_repeat import successful  # noqa: F401


def _replay(adapter):
    """The publication stream as the controller builds it at startup."""
    for row in adapter.archive.iter_records(EvidenceSummary, copy_records=False):
        record_su_publication(adapter, row)
    return adapter._su_repeat_publication


def test_fill_copies_the_recent_setup_with_the_source_budget_and_records_idle_fill(successful):
    adapter, source, evidence = successful
    anchor = evidence.su_anchor_result_id
    launch_ = try_idle_fill(adapter, evidence, tick_id="tick006")
    assert launch_ is not None and launch_.mode is None
    cid = launch_.candidate_id
    state = adapter.ledger.read()
    batch = state["batches"][cid]
    origin = batch["su_repeat_origin"]
    assert origin["kind"] == "idle_fill" and copy_kind(batch) == "idle_fill"
    assert origin["origin_result_id"] == anchor == origin["receipt_ref"]["local_id"]
    assert origin["source_candidate_id"] == source.candidate_id and origin["evidence_tick"] == evidence.tick_id
    assert origin["reason"] == launch_.system_reason and "no queued work" in origin["reason"]
    assert (origin["copy_index"], origin["setup_founders"], origin["setup_generation_gpu_h"]) == (0, 1, .02)
    assert origin["setup_su_per_gpu_h"] == pytest.approx(50.)
    assert origin["setup_sha256"] == setup_key(to_jsonable(source))
    # The source's generation cap and parent, a fresh candidate ID and the first canonical evaluation.
    assert batch["cap_gpu_h"] == .1 and batch["charged_gpu_h"] == 0. and batch["lease_revision"] == 1
    assert batch["approved_candidate"] == to_jsonable(replace(source, candidate_id=cid))
    assert batch["wave_request_id"] == f"idle_fill:{cid}"
    decision = state["scientific_decisions"][batch["wave_request_id"]]
    assert decision["actions"] == [] and decision["system_action"]["action"] == "idle_fill"
    assert decision["approved_candidate_ids"] == [cid]
    event = adapter.ledger.events()[-1]
    assert event["event"] == "idle_fill"
    assert event["payload"] == {"request_id": f"idle_fill:{cid}", "origin_result_id": anchor,
                                "reason": origin["reason"]}
    # The next decision sees the fill as a running batch it can review.
    row = active_work(state["batches"], [], review_batch_ids=(cid,), now=time.time())["items"][cid]
    assert row["idle_fill_of"] == {"candidate_id": source.candidate_id, "su_result_id": anchor}
    assert "su_repeat_of" not in row
    pending = []
    runtime.queue_approved_generation(adapter, pending, candidate_ids=(cid,))
    assert pending == [cid]


def test_without_a_founder_from_a_copy_copies_stop_at_four_per_setup_including_the_su_repeat(successful):
    adapter, source, evidence = successful
    repeat = try_su_repeat(adapter, evidence, tick_id="tick006")
    assert repeat is not None
    fills = [try_idle_fill(adapter, evidence, tick_id=f"tick{7 + n:03d}") for n in range(BASE_COPIES - 1)]
    assert all(fills) and len({f.candidate_id for f in fills} | {repeat.candidate_id}) == BASE_COPIES
    state = adapter.ledger.read()
    assert [state["batches"][f.candidate_id]["su_repeat_origin"]["copy_index"] for f in fills] == [1, 2, 3]
    assert copy_kind(state["batches"][repeat.candidate_id]) == "su_repeat"  # no kind: an SU repeat
    assert copy_kind(state["batches"][source.candidate_id]) is None
    keys = {setup_key(state["batches"][cid]["approved_candidate"])
            for cid in (source.candidate_id, repeat.candidate_id, *(f.candidate_id for f in fills))}
    assert keys == {setup_key(to_jsonable(source))}
    before = adapter.ledger.read()
    assert try_idle_fill(adapter, evidence, tick_id="tick011") is None
    assert adapter.ledger.read() == before


def test_a_founder_published_more_than_two_hours_ago_is_not_filled(successful):
    adapter, _, evidence = successful
    stream = _replay(adapter)
    stream.discoveries[:] = [replace(item, at=time.time() - WINDOW_S - 1) for item in stream.discoveries]
    before = adapter.ledger.read()
    assert try_idle_fill(adapter, evidence, tick_id="tick006") is None
    assert adapter.ledger.read() == before
    # Inside the window the same setup is eligible.
    stream.discoveries[:] = [replace(item, at=time.time() - WINDOW_S + 60) for item in stream.discoveries]
    adapter._idle_fill_last_refusal = None
    assert try_idle_fill(adapter, evidence, tick_id="tick007") is not None


@pytest.mark.parametrize("failure", ["unpublished", "partial", "unhealthy", "stop", "source_stop", "copy_stop",
                                     "deadline", "insufficient_with_retries", "allocation_closed",
                                     "dispatch_closed"])
def test_every_existing_block_stops_the_fill_without_a_commit(successful, failure, monkeypatch):
    adapter, source, evidence = successful
    ledger = adapter.ledger
    if failure == "unpublished":
        evidence = replace(evidence, tick_id="unpublished")
    elif failure == "partial":
        adapter.archive.append(replace(evidence, tick_id="tick007", foldseek_su_coverage=.5))
    elif failure == "dispatch_closed":
        monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", "1")
    elif failure == "copy_stop":
        repeat = try_su_repeat(adapter, evidence, tick_id="tick006")
        ledger._mutate("fixture", {}, lambda state: state["batches"][repeat.candidate_id].update(stop_requested=True))
    else:
        def change(state):
            if failure == "unhealthy":
                state["evaluator_health"] = "unverified"
            if failure == "stop":
                state["scientific_stop_requested"] = True
            if failure == "source_stop":
                state["batches"][source.candidate_id]["stop_requested"] = True
            if failure == "deadline":
                state["allocation_deadline_epoch"] = 1
            if failure == "allocation_closed":
                state["allocation_closed_at"] = 1.
            if failure == "insufficient_with_retries":
                state["L_reservation"] = "measured"
                state["total_gpu_h"] = state["spent_gpu_h"] + .1 + .5 * state["L_cap_gpu_h"]
        ledger._mutate("fixture", {}, change)
    before = ledger.read()
    assert try_idle_fill(adapter, evidence, tick_id="tick008") is None
    assert ledger.read() == before


# ------------------------------------------------------------------ order (ledger and stream only)

def _state(now):
    """Setups A..G: founders (result IDs f*) map to source batches through complete canonical receipts."""
    batches, obligations = {}, {}

    def add(bid, setup, *, charged, copy=None, stop=False):
        batches[bid] = {"approved_candidate": {"candidate_id": bid, "method_family": setup}, "charged_gpu_h": charged,
                        **({"su_repeat_origin": {"kind": copy} if copy == "idle_fill" else {}} if copy else {}),
                        **({"stop_requested": True} if stop else {})}

    def founder(result_id, bid):
        obligations[f"o-{result_id}"] = {"receipt_ref": {"local_id": result_id}, "status": "complete",
                                         "canonical_primary": True, "batch_id": bid}

    add("A0", "A", charged=.5)
    founder("fA1", "A0")
    founder("fA2", "A0")
    add("B0", "B", charged=.1)
    add("B1", "B", charged=.1, copy="su_repeat")
    founder("fB", "B1")  # a founder from a copy is attributed to its setup
    add("C0", "C", charged=.5)
    founder("fC", "C0")
    add("D0", "D", charged=.1)
    founder("fD", "D0")
    add("E0", "E", charged=.1)
    for n in range(BASE_COPIES):
        add(f"E{n + 1}", "E", charged=.1, copy="idle_fill")
    founder("fE", "E0")
    add("F0", "F", charged=.1)
    add("F1", "F", charged=0., copy="idle_fill", stop=True)
    founder("fF", "F0")
    add("G0", "G", charged=0.)
    founder("fG", "G0")
    discoveries = [Discovery("fA1", "t1", now - WINDOW_S - 900),  # outside the window, still attributed
                   Discovery("fD", "t2", now - WINDOW_S - 1),     # only founder outside the window
                   Discovery("fA2", "t3", now - 3000), Discovery("fB", "t4", now - 2500),
                   Discovery("fC", "t5", now - 2000), Discovery("fE", "t6", now - 100),
                   Discovery("fF", "t7", now - 100), Discovery("fG", "t8", now - 50)]
    adapter = SimpleNamespace(_su_repeat_publication=_Publications(discoveries=discoveries))
    return adapter, {"batches": batches, "obligations": obligations}


def _key(setup):
    return setup_key({"candidate_id": "any", "method_family": setup})


def test_order_is_fewest_copies_then_su_per_gpu_h_then_newest():
    now = 1e9
    adapter, state = _state(now)
    order = eligible_setups(adapter, state, now=now)
    names = {_key(s): s for s in "ABCDEFG"}
    assert [names[s.key] for s in order] == ["A", "C", "G", "B"]
    a, c, g, b = order
    assert (a.founders, a.generation_gpu_h, a.su_per_gpu_h, a.anchor, a.copies) == (2, .5, 4., "fA2", 0)
    assert (c.su_per_gpu_h, b.su_per_gpu_h, b.copies, b.anchor) == (2., 5., 1, "fB")
    assert g.su_per_gpu_h is None  # no charged generation GPU-h yet: after measured setups


def test_a_copy_rotates_the_setup_behind_less_copied_ones():
    now = 1e9
    adapter, state = _state(now)
    state["batches"]["A1"] = {"approved_candidate": {"candidate_id": "A1", "method_family": "A"},
                              "charged_gpu_h": .5, "su_repeat_origin": {"kind": "idle_fill"}}
    names = {_key(s): s for s in "ABCDEFG"}
    # A now has one copy and 2 founders / 1.0 GPU-h; B (one copy, 5 SU per GPU-h) precedes it.
    assert [names[s.key] for s in eligible_setups(adapter, state, now=now)] == ["C", "G", "B", "A"]


def test_each_founder_from_a_copy_earns_four_more_copies():
    now = 1e9
    adapter, state = _state(now)
    names = {_key(s): s for s in "ABCDEFG"}
    # E has its four base copies; its only founder came from the source batch: not eligible.
    assert "E" not in [names[s.key] for s in eligible_setups(adapter, state, now=now)]
    # A founder from copy E1 earns four more copies.
    state["obligations"]["o-fE1"] = {"receipt_ref": {"local_id": "fE1"}, "status": "complete",
                                     "canonical_primary": True, "batch_id": "E1"}
    adapter._su_repeat_publication.discoveries.append(Discovery("fE1", "t9", now - 10))
    e = next(s for s in eligible_setups(adapter, state, now=now) if names[s.key] == "E")
    assert (e.copies, e.copy_founders, e.allowance) == (BASE_COPIES, 1, BASE_COPIES + COPIES_PER_COPY_FOUNDER)
    assert (e.founders, e.anchor) == (2, "fE1")
    # The earned copies are used up like the base ones.
    for n in range(BASE_COPIES, BASE_COPIES + COPIES_PER_COPY_FOUNDER):
        state["batches"][f"E{n + 1}"] = {"approved_candidate": {"candidate_id": f"E{n + 1}", "method_family": "E"},
                                         "charged_gpu_h": .1, "su_repeat_origin": {"kind": "idle_fill"}}
    assert "E" not in [names[s.key] for s in eligible_setups(adapter, state, now=now)]


def test_the_fill_records_the_copy_allowance(successful):
    adapter, _, evidence = successful
    launch_ = try_idle_fill(adapter, evidence, tick_id="tick006")
    origin = adapter.ledger.read()["batches"][launch_.candidate_id]["su_repeat_origin"]
    assert (origin["setup_copy_founders"], origin["setup_copy_allowance"]) == (0, BASE_COPIES)
    assert f"copy 1 of {BASE_COPIES} " in origin["reason"] and "0 from copies" in origin["reason"]


def test_without_a_publication_stream_nothing_is_eligible():
    assert eligible_setups(SimpleNamespace(), {"batches": {}, "obligations": {}}, now=1e9) == []


# ------------------------------------------------------------------ controller hook

class _Loop(SimpleNamespace):
    def _gpu_pending(self):
        return list(self.pending)

    def _dispatch_pending(self):
        self.dispatched.extend(self.pending)


class _Pool(list):
    def first(self):
        return self[0]

    def discard(self, item):
        self.remove(item)

    def prune(self, state):
        pass


@pytest.fixture
def hook(monkeypatch, tmp_path):
    from trex.execution import control_actions, provider_budget
    monkeypatch.setattr(provider_budget.ProviderBudget, "__init__", lambda self, root: None)
    monkeypatch.setattr(provider_budget.ProviderBudget, "exhausted", lambda self: False)
    monkeypatch.setattr(runtime, "queue_approved_generation",
                        lambda adapter, pending, *, candidate_ids: pending.extend(candidate_ids))
    offers = {"deferred": False}
    monkeypatch.setattr(control_actions, "apply_standby",
                        lambda adapter, item: None if offers["deferred"] else
                        SimpleNamespace(candidate_id=item.candidate.candidate_id))
    fills = []

    def fill(adapter, evidence, *, tick_id):
        if len(fills) >= offers.get("supply", 99):
            return None
        fills.append(tick_id)
        return SimpleNamespace(candidate_id=f"fill-{len(fills)}", system_reason="fixture")
    monkeypatch.setattr(idle_fill, "try_idle_fill", fill)

    def make(*, free, pending=(), standby=(), published=True):
        items = [SimpleNamespace(candidate=SimpleNamespace(candidate_id=c), tick_id="tick001", tier="continued",
                                 decision=SimpleNamespace(global_rank=2)) for c in standby]
        evidence = SimpleNamespace(tick_id="tick005", su_anchor_result_id="SU-founder")
        return _Loop(ready_pool=_Pool(items), llm_stop=None, last_repeat_anchor="SU-founder",
                     repeat_evidence=(evidence, "SU-founder") if published else None,
                     runner=SimpleNamespace(busy=True, _outcome=None), pending=list(pending), dispatched=[],
                     tranches=SimpleNamespace(ledger=SimpleNamespace(_read_view=lambda: {"evaluator_health": "healthy"})),
                     pool=[SimpleNamespace(gpu_id=g, busy=g >= free) for g in range(3)],
                     archive=SimpleNamespace(root=tmp_path))
    return SimpleNamespace(make=make, fills=fills, offers=offers)


def test_one_fill_per_free_worker_when_nothing_is_queued(hook):
    from trex.controller import _TrancheLoop
    loop = hook.make(free=2)
    _TrancheLoop._dispatch_standby(loop)
    assert loop.dispatched == ["fill-1", "fill-2"] and hook.fills == ["tick005", "tick005"]


def test_no_fill_while_anything_is_queued_or_an_offer_waits(hook):
    from trex.controller import _TrancheLoop
    _TrancheLoop._dispatch_standby(hook.make(free=2, pending=("approved",)))
    hook.offers["deferred"] = True
    _TrancheLoop._dispatch_standby(hook.make(free=2, standby=("waiting",)))
    _TrancheLoop._dispatch_standby(hook.make(free=2, published=False))
    stopped = hook.make(free=2)
    stopped.llm_stop = "outage"
    _TrancheLoop._dispatch_standby(stopped)
    collecting = hook.make(free=2)
    collecting.runner._outcome = ({}, None)
    _TrancheLoop._dispatch_standby(collecting)
    assert hook.fills == []


def test_an_offer_that_starts_takes_its_worker_before_a_fill(hook):
    from trex.controller import _TrancheLoop
    loop = hook.make(free=2, standby=("granted",))
    _TrancheLoop._dispatch_standby(loop)
    assert loop.dispatched == ["granted", "fill-1"]


def test_a_refused_fill_ends_the_pass(hook):
    from trex.controller import _TrancheLoop
    hook.offers["supply"] = 1
    loop = hook.make(free=3)
    _TrancheLoop._dispatch_standby(loop)
    assert loop.dispatched == ["fill-1"] and hook.fills == ["tick005"]


def test_no_fill_between_decisions(hook):
    """Fills use the time a decision is being made; between decisions the next decision's launches go first."""
    from trex.controller import _TrancheLoop
    loop = hook.make(free=2)
    loop.runner.busy = False
    _TrancheLoop._dispatch_standby(loop)
    assert loop.dispatched == [] and hook.fills == []


def test_fills_while_a_failed_decision_waits_to_retry(hook):
    """A failed or faulted planning decision waiting for its retry leaves the workers free, as a decision
    in flight does: idle fills take them."""
    from trex.controller import _TrancheLoop
    loop = hook.make(free=2)
    loop.runner.busy = False
    loop.retry_planning_at = time.time() + 600
    _TrancheLoop._dispatch_standby(loop)
    assert loop.dispatched == ["fill-1", "fill-2"] and hook.fills == ["tick005", "tick005"]


def test_an_su_repeat_takes_one_of_the_free_workers(hook, monkeypatch):
    """Three free workers, one SU repeat: two idle fills, never a fourth launch."""
    from trex.controller import _TrancheLoop
    from trex.execution import su_repeat
    monkeypatch.setattr(su_repeat, "try_su_repeat",
                        lambda adapter, evidence, *, tick_id: SimpleNamespace(candidate_id="repeat"))
    loop = hook.make(free=3)
    loop.last_repeat_anchor = None  # a new published founder
    _TrancheLoop._dispatch_standby(loop)
    assert loop.dispatched == ["repeat", "fill-1", "fill-2"]
