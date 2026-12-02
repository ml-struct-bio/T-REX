"""Family comparison (L1/L2), first lease of a family without strict successes (L3) and the review view (L4)."""
from types import SimpleNamespace

import pytest

from trex.evidence.family_comparison import BEST_MIN_GPU_H, compare, poisson_interval
from trex.execution import first_lease
from trex.execution.campaign_runtime import review_comparison


def test_poisson_interval_matches_the_exact_garwood_bounds():
    lo, hi = poisson_interval(0)
    assert lo == 0 and hi == pytest.approx(2.9957, abs=1e-3)  # -ln(0.05)
    lo, hi = poisson_interval(4)
    assert lo == pytest.approx(1.3663, abs=1e-3) and hi == pytest.approx(9.1535, abs=1e-3)
    with pytest.raises(ValueError):
        poisson_interval(-1)


def _accounting():
    # Route GPU-h, evaluated designs, strict rows and SU of CD45 L1-L4 seed 0 at the end of the run
    # (native/evaluation split made up), plus a made-up long family without SU.
    return {"complexa_mcts": {"native_gpu_h": 9.0, "canonical_evaluation_gpu_h": 0.2879, "canonical_L_evaluated": 203,
                              "strict_rows": 29, "owned_su": 25},
            "rfd4_proteina": {"native_gpu_h": 0.0337, "canonical_evaluation_gpu_h": 0.077, "canonical_L_evaluated": 16,
                              "strict_rows": 0, "owned_su": 0},
            "pxdesign": {"native_gpu_h": 40.0, "canonical_evaluation_gpu_h": 0.0, "canonical_L_evaluated": 400,
                         "strict_rows": 0, "owned_su": 0}}


def test_a_zero_from_few_designs_is_not_ruled_out_and_a_long_zero_is_below_best():
    out = compare(_accounting(), ["complexa_mcts", "rfd4_proteina", "pxdesign", "esmfold2_design"])
    rows = out["families"]
    assert out["best_family"] == "complexa_mcts" and out["best_su_per_gpu_h_lower"] == pytest.approx(1.871, abs=1e-3)
    assert rows["complexa_mcts"]["evidence"] == "measured"
    assert rows["rfd4_proteina"] == {"route_gpu_h": 0.1107, "evaluated": 16, "strict": 0, "su": 0, "su_per_gpu_h": 0.0,
                                     "su_per_gpu_h_90": [0.0, pytest.approx(27.06, abs=0.01)], "evidence": "not_ruled_out"}
    assert rows["pxdesign"]["evidence"] == "below_best"  # 0 SU over 40 GPU-h: upper bound 0.075 < 1.871
    assert rows["esmfold2_design"] == {"route_gpu_h": 0.0, "evaluated": 0, "strict": 0, "su": 0, "evidence": "not_ruled_out"}
    assert {row["evidence"] for row in rows.values()} <= {"measured", "not_ruled_out", "below_best", "unknown"}


def test_a_family_with_su_can_be_below_best():
    # CbAgo L1-L4 seed 0: PXDesign 3 SU over 1.62 GPU-h next to RFD4 255 SU over 7.21 GPU-h.
    out = compare({"rfd4_proteina": {"native_gpu_h": 7.21, "owned_su": 255},
                   "pxdesign": {"native_gpu_h": 1.62, "owned_su": 3}})
    assert out["families"]["pxdesign"]["evidence"] == "below_best" and out["families"]["rfd4_proteina"]["evidence"] == "measured"


def test_the_best_family_needs_the_minimum_recorded_gpu_h_and_missing_counts_are_unknown():
    out = compare({"proteinmpnn_redesign": {"native_gpu_h": 0.02, "owned_su": 1},
                   "rfd4_proteina": {"native_gpu_h": 1.0, "owned_su": 0},
                   "bindcraft2": {"native_gpu_h": 1.0, "owned_su": None}})
    assert out["best_family"] is None and out["best_min_gpu_h"] == BEST_MIN_GPU_H
    assert out["families"]["proteinmpnn_redesign"]["evidence"] == "measured"
    assert out["families"]["rfd4_proteina"]["evidence"] == "not_ruled_out"  # nothing to compare with
    assert out["families"]["bindcraft2"]["evidence"] == "unknown"


def _state(**batches):
    return {"batches": batches}


def test_first_lease_of_a_family_without_strict_is_clamped():
    batch = {"method_family": "bindcraft2", "cap_gpu_h": 1.5, "next_review_after_s": 3600}
    record = first_lease.clamp(batch, _state(), proven=set())
    assert (batch["cap_gpu_h"], batch["next_review_after_s"]) == (0.5, 900.0)
    assert record == batch["first_lease_clamp"] == {
        "rule": "first_lease_family_without_strict", "family": "bindcraft2", "requested_gpu_h": 1.5, "cap_gpu_h": 0.5,
        "first_lease_cap_gpu_h": 0.5, "requested_review_s": 3600, "next_review_after_s": 900.0}


def test_the_cap_is_never_below_what_the_family_needed_for_finals():
    state = _state(a={"method_family": "bindcraft2", "batch_sealed": True, "final_rows": [{}], "charged_gpu_h": 0.7},
                   b={"method_family": "bindcraft2", "batch_sealed": True, "final_rows": [], "charged_gpu_h": 0.2},
                   c={"method_family": "bindcraft2", "batch_sealed": True, "final_rows": [{}], "charged_gpu_h": 1.1})
    assert first_lease.first_lease_cap(state, "bindcraft2") == 0.7
    assert first_lease.first_lease_cap(state, "rfd4_proteina") == first_lease.FIRST_LEASE_GPU_H


@pytest.mark.parametrize("batch,proven", [
    ({"method_family": "rfd4_proteina", "cap_gpu_h": 1.5, "next_review_after_s": 3600}, {"rfd4_proteina"}),
    ({"method_family": "proton_pottsmpnn_redesign", "native_resource": "cpu", "cap_gpu_h": 1.5, "next_review_after_s": 3600}, set()),
    ({"method_family": "bindcraft2", "su_repeat_origin": {"kind": "idle_fill"}, "cap_gpu_h": 1.5, "next_review_after_s": 3600}, set()),
    ({"method_family": "bindcraft2", "cap_gpu_h": 0.3, "next_review_after_s": 600}, set()),
])
def test_proven_cpu_copied_or_already_short_leases_are_unchanged(batch, proven):
    before = dict(batch)
    assert first_lease.clamp(batch, _state(), proven) is None and batch == before


def _records(*rows):
    return [SimpleNamespace(bins={"canonical_evaluation_class": cls, "generation_launch_id": gid}) for gid, cls in rows]


def test_strict_families_follow_the_generating_launch():
    archive = SimpleNamespace(iter_records=lambda cls, copy_records=False: _records(("g1", "strict"), ("g2", "near_miss")))
    state = _state(g1={"method_family": "rfd4_proteina"}, g2={"method_family": "bindcraft2"})
    assert first_lease.strict_families(SimpleNamespace(archive=archive), state) == {"rfd4_proteina"}


def test_the_review_view_shows_recorded_progress_without_projections():
    accounting = {"bindcraft2": {"native_gpu_h": 7.6086, "canonical_evaluation_gpu_h": 0.0427},
                  "rfd4_proteina": {"native_gpu_h": 0.0151, "canonical_evaluation_gpu_h": 0.0443}}
    ledger = {"columns": ["family", "owned_su", "strict_rows", "near_miss_rows"],
              "routes": {"r1": ["bindcraft2", 4, 17, 13], "r2": ["rfd4_proteina", 0, 0, 0]}, "total": 2, "shown": 2}
    evidence = SimpleNamespace(family_route_accounting=accounting, route_ledger=ledger)
    archive = SimpleNamespace(iter_records=lambda cls, copy_records=False: _records(("b1", "strict"), ("b2", "strict"), ("b2", "strict")))
    view = {"items": {"b1": {"method": "rfd4_proteina", "state": "claimed", "cap_gpu_h": 0.5, "elapsed_worker_gpu_h": 0.1},
                      "b2": {"method": "bindcraft2", "state": "claimed", "cap_gpu_h": 1.5, "elapsed_worker_gpu_h": 0.5},
                      "q": {"method": "bindcraft2", "state": "reserved", "cap_gpu_h": 1.5}}}
    review_comparison(SimpleNamespace(archive=archive), evidence, _state(), view,
                      {"bindcraft2": {"executable": True}, "rfd4_proteina": {"executable": True}})
    b1, b2 = view["items"]["b1"], view["items"]["b2"]
    assert b1["strict_so_far"] == 1 and b1["family_evidence"]["evidence"] == "not_ruled_out"
    assert b2["strict_so_far"] == 2 and b2["family_evidence"]["su"] == 4
    assert b2["family_evidence"]["su_per_gpu_h_90"] == pytest.approx([0.179, 1.196], abs=1e-3)
    assert not {"opportunity", "su_at_best_lower_bound"} & (b1.keys() | b2.keys())  # no projected SU
    assert "strict_so_far" not in view["items"]["q"] and "comparison_meaning" in view


# --- A first lease is not ended before its first final (first_lease.extend_without_finals) ---------------

class _Ledger:
    """Lease views and a lock-free ``_mutate`` over one in-memory state."""

    def __init__(self, state, refuse=False):
        self.state, self.refuse, self.events = state, refuse, []

    def lease(self, cid):
        batch = self.state["batches"][cid]
        return {k: batch.get(k) for k in ("cap_gpu_h", "native_resource", "lease_expires_at", "stop_requested",
                                          "batch_sealed")}

    def _mutate(self, event, payload, fn):
        from trex.execution.tranches import ReservationRejected
        self.events.append((event, payload))
        if self.refuse and "refused" not in payload:
            raise ReservationRejected("Campaign ceiling (GPU-h): short 0.4")
        return fn(self.state)


def _clamped(**extra):
    return {"method_family": "bindcraft2", "cap_gpu_h": 0.5, "charged_gpu_h": 0.4, "lease_expires_at": 1e12,
            "batch_sealed": False, "final_rows": [], "invalid_finals": {}, "lease_revision": 1,
            "first_lease_clamp": {"requested_gpu_h": 1.5}, **extra}


def _slot(cid, launched_at, **delta):
    return SimpleNamespace(cand=SimpleNamespace(candidate_id=cid, config_delta=delta), gpu_id=0, launched_at=launched_at)


NOW = 1_000_000.0
NEAR = NOW - (0.5 * 3600 - 300)  # 300 s before the 0.5 GPU-h cap
FAR = NOW - 600  # 20 minutes before it


def test_a_clamped_launch_without_finals_gets_its_approved_gpu_h_once():
    ledger, checked = _Ledger(_state(b=_clamped())), set()
    [record] = first_lease.extend_without_finals(ledger, [_slot("b", NEAR)], checked, now=NOW)
    batch = ledger.state["batches"]["b"]
    assert record == {"candidate_id": "b", "rule": "first_lease_without_finals", "at": NOW, "cap_gpu_h_before": 0.5,
                      "cap_gpu_h": 1.5}
    assert (batch["cap_gpu_h"], batch["lease_revision"], batch["first_lease_extension"]["cap_gpu_h"]) == (1.5, 2, 1.5)
    assert first_lease.extend_without_finals(ledger, [_slot("b", NEAR)], checked, now=NOW) == []
    assert len(ledger.events) == 1


@pytest.mark.parametrize("batch,launched_at", [
    (_clamped(final_rows=[{"ordinal": 0}]), NEAR),                    # it has a final: the clamp stays
    (_clamped(invalid_finals={"k": {"reason": "x"}}), NEAR),          # an invalid final is a final too
    (_clamped(), FAR),                                                # not yet near the cap
    (_clamped(first_lease_clamp=None), NEAR),                         # not a clamped first lease
    (_clamped(stop_requested=True), NEAR),                            # the Supervisor stopped it
    (_clamped(lease_expires_at=NOW + 60), NEAR),                      # its expiry, not its cap, ends it
])
def test_no_extension_with_a_final_far_from_the_cap_or_without_a_clamp(batch, launched_at):
    ledger = _Ledger(_state(b=batch))
    assert first_lease.extend_without_finals(ledger, [_slot("b", launched_at)], set(), now=NOW) == []
    assert ledger.state["batches"]["b"]["cap_gpu_h"] == 0.5 and "first_lease_extension" not in ledger.state["batches"]["b"]


def test_evaluation_attempts_and_short_copies_never_reach_the_ledger():
    ledger = _Ledger(_state(b=_clamped(cap_gpu_h=0.05), e=_clamped()))
    slots = [_slot("b", NOW - 120), _slot("e", NEAR, tranche_obligation_id="o1")]
    assert first_lease.extend_without_finals(ledger, slots, set(), now=NOW) == [] and ledger.events == []


def test_an_extension_the_budget_cannot_cover_is_refused_and_recorded():
    ledger = _Ledger(_state(b=_clamped()), refuse=True)
    [record] = first_lease.extend_without_finals(ledger, [_slot("b", NEAR)], set(), now=NOW)
    assert record["refused"].startswith("Campaign ceiling") and ledger.state["batches"]["b"]["cap_gpu_h"] == 0.5
    assert ledger.state["batches"]["b"]["first_lease_extension"] == {k: v for k, v in record.items() if k != "candidate_id"}


# --- The same with the real ledger: reservation and the copy budget (su_repeat._source_budget) -----------

from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: E402,F401


@pytest.fixture
def structural_rules(monkeypatch):
    from trex import decision_rule_profiles
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)


def test_the_ledger_reserves_the_extension_and_a_copy_gets_the_approved_gpu_h(campaign, structural_rules):
    from trex.execution import su_repeat
    from trex.execution.control_actions import apply_actions
    from trex.tests.fixtures.campaign_control import action, built, launch
    adapter, evidence = campaign
    _, first = built(evidence)
    native = 1.5
    proposal = action(evidence, first, budget=native)
    assert list(apply_actions(adapter, evidence.task_context, [proposal], [first], decision_id="one",
                              selected_launches=[launch(first)])) == [first.candidate_id]
    state = adapter.ledger.read()
    batch = state["batches"][first.candidate_id]
    assert batch["cap_gpu_h"] == first_lease.FIRST_LEASE_GPU_H and batch["first_lease_clamp"]["requested_gpu_h"] == native
    # A copy of this setup (made only after it found an SU) gets the approved GPU-h, not the shortened cap.
    assert su_repeat._source_budget(adapter, state, batch)[0] == native
    reserved = adapter.ledger.summary()["reserved_gpu_h"]
    cap_end = proposal["resource_increment"]["lease_expires_at"] - 3600  # well before the lease expiry
    launched_at = cap_end - first_lease.FIRST_LEASE_GPU_H * 3600
    [record] = first_lease.extend_without_finals(adapter.ledger, [_slot(first.candidate_id, launched_at)], set(),
                                                 now=cap_end - 300)
    assert record["cap_gpu_h"] == pytest.approx(native)
    assert adapter.ledger.read()["batches"][first.candidate_id]["cap_gpu_h"] == pytest.approx(native)
    assert adapter.ledger.lease(first.candidate_id)["cap_gpu_h"] == pytest.approx(native)  # what the watcher reads
    assert adapter.ledger.summary()["reserved_gpu_h"] == pytest.approx(reserved + native - first_lease.FIRST_LEASE_GPU_H)


@pytest.mark.parametrize("error,retried", [(OSError("ledger storage unavailable"), True),
                                           (KeyError("unexpected ledger shape"), False)])
def test_a_failed_extension_does_not_end_the_run(capsys, error, retried):
    """A storage error is tried again on the next pass; any other error gives the launch up (it keeps
    its shortened cap). Neither reaches the loop."""
    from trex.controller import _TrancheLoop

    class Broken(_Ledger):
        def _mutate(self, event, payload, fn):
            raise error

    loop = object.__new__(_TrancheLoop)
    slot = SimpleNamespace(cand=SimpleNamespace(candidate_id="b", config_delta={}), gpu_id=0,
                           launched_at=__import__("time").time() - (0.5 * 3600 - 300), busy=True, is_done=lambda: False)
    loop.tranches = SimpleNamespace(adaptive=True, ledger=Broken(_state(b=_clamped(lease_expires_at=1e13))))
    loop.pool, loop.first_lease_checked = [slot], set()
    loop._extend_first_leases()  # no exception reaches the loop
    assert f"first_lease_error] {type(error).__name__}" in capsys.readouterr().out
    assert loop.first_lease_checked == (set() if retried else {"b"})
    loop._extend_first_leases()
    assert bool(capsys.readouterr().out) is retried
