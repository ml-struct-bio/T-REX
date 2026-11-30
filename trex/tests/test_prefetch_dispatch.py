"""Test queue dispatch and replenishment with mocked worker slots."""

from __future__ import annotations

import dataclasses

from trex.controller import (_dispatch_pending_to_free_slots)
from trex.schemas import EvidenceSummary, LaunchDecision


class _Slot:
    def __init__(self, gid: str):
        self.slot_id = int(gid) if str(gid).isdigit() else 0
        self.gpu_id = gid
        self.proc = None
        self.cand = None
        self.out_dir = None
        self.parent_pdb_str = None
        self.parent_result_id = None
        self.tick_id = None
        self.launched_at = None

    @property
    def busy(self) -> bool:
        return self.proc is not None


class _Cand:
    def __init__(self, cid: str, family: str = "", expected_signal: str = "", supervisor_mode: str = ""):
        self.candidate_id = cid
        self.method_family = family
        self.expected_signal = expected_signal
        self.supervisor_mode = supervisor_mode


def _ok_dispatch(cand, *, gpu_id, **kw):
    # (proc, out_dir, parent_pdb_str, parent_result_id)
    return (object(), f"/out/{gpu_id}", "parent.pdb", "r_parent")


def _evidence(state: str = "stalled") -> EvidenceSummary:
    return EvidenceSummary(
        target_id="t", target_class="test",
        tick_id="tick001", elapsed_wall_h=0.0, remaining_wall_h=10.0,
        completed_children=0, pending_children=1, recorded_gpu_h_total=0.0,
        recent_allocated_worker_gpu_h=0.0, strict_count=0,
        run_su_count=0, run_su_count_delta=0, su_per_gpu_h_recent=None,
        duplicate_fraction=None, top_bin_share=None, axis_stats={}, joint_patterns=[],
        near_miss_count=0,



        state_label=state, design_examples=[],
    )


class _Archive:
    def __init__(self, evidence):
        self.evidence = evidence
        self.records = []

    def iter_records(self, kind):
        if kind is EvidenceSummary:
            return iter([self.evidence])
        return iter([r for r in self.records if isinstance(r, kind)])

    def append(self, rec):
        self.records.append(rec)
        return None


def test_fills_all_free_slots_in_order():
    pool = [_Slot("1"), _Slot("2"), _Slot("3")]
    pending = ["c1", "c2", "c3", "c4"]
    cand_by_id = {c: _Cand(c) for c in pending}
    n = _dispatch_pending_to_free_slots(
        pool, pending, cand_by_id,
        archive=None, target=None, target_pdb="t.pdb",
        archive_root="/a", round_id=1, dispatch_fn=_ok_dispatch,
    )
    assert n == 3
    assert all(s.busy for s in pool)
    assert pending == ["c4"], "one candidate should remain queued"
    assert [s.cand.candidate_id for s in pool] == ["c1", "c2", "c3"]


def test_skips_infeasible_then_dispatches_next():
    pool = [_Slot("1")]
    pending = ["bad", "good"]
    cand_by_id = {"bad": _Cand("bad"), "good": _Cand("good")}

    def dispatch(cand, *, gpu_id, **kw):
        return None if cand.candidate_id == "bad" else _ok_dispatch(cand, gpu_id=gpu_id)

    n = _dispatch_pending_to_free_slots(
        pool, pending, cand_by_id,
        archive=None, target=None, target_pdb="t.pdb",
        archive_root="/a", round_id=1, dispatch_fn=dispatch,
    )
    assert n == 1
    assert pool[0].busy and pool[0].cand.candidate_id == "good"
    assert pending == [], "infeasible 'bad' dropped, 'good' dispatched"


def test_busy_slots_untouched_and_empty_queue_is_noop():
    busy = _Slot("1"); busy.proc = object()  # already running
    free = _Slot("2")
    pool = [busy, free]
    # empty queue → nothing dispatched, busy slot untouched
    n = _dispatch_pending_to_free_slots(
        pool, [], {}, archive=None, target=None, target_pdb="t",
        archive_root="/a", round_id=1, dispatch_fn=_ok_dispatch,
    )
    assert n == 0
    assert free.proc is None and busy.busy

    # one queued → only the free slot is filled, busy slot keeps its proc
    orig_proc = busy.proc
    n = _dispatch_pending_to_free_slots(
        pool, ["c1"], {"c1": _Cand("c1")}, archive=None, target=None,
        target_pdb="t", archive_root="/a", round_id=2, dispatch_fn=_ok_dispatch,
    )
    assert n == 1
    assert free.busy and busy.proc is orig_proc


def test_transient_dispatch_failure_requeued_for_retry():
    """Requeue transient dispatch failures within the retry limit."""
    pool = [_Slot("1")]
    pending = ["c1"]
    retries: dict[str, int] = {}
    n = _dispatch_pending_to_free_slots(
        pool, pending, {"c1": _Cand("c1")}, archive=None, target=None,
        target_pdb="t", archive_root="/a", round_id=1,
        dispatch_fn=lambda *a, **k: None,  # always (transiently) fails
        dispatch_retries=retries,
    )
    assert n == 0
    assert pending == ["c1"], "transient failure re-queued for a later round"
    assert retries["c1"] == 1


def test_dispatch_retry_is_bounded_no_infinite_requeue():
    """After _MAX_DISPATCH_RETRIES, a persistently-failing candidate is dropped."""
    from trex.controller import _MAX_DISPATCH_RETRIES
    pool = [_Slot("1")]
    pending = ["c1"]
    retries: dict[str, int] = {}
    for _ in range(_MAX_DISPATCH_RETRIES):  # slot never fills (dispatch fails) → stays free
        _dispatch_pending_to_free_slots(
            pool, pending, {"c1": _Cand("c1")}, archive=None, target=None,
            target_pdb="t", archive_root="/a", round_id=1,
            dispatch_fn=lambda *a, **k: None, dispatch_retries=retries,
        )
        assert pending == ["c1"]
    _dispatch_pending_to_free_slots(
        pool, pending, {"c1": _Cand("c1")}, archive=None, target=None,
        target_pdb="t", archive_root="/a", round_id=1,
        dispatch_fn=lambda *a, **k: None, dispatch_retries=retries,
    )
    assert pending == [], "dropped after the retry cap (no infinite re-queue)"


def test_no_retries_dict_preserves_original_drop_behavior():
    """Backward-compat: without dispatch_retries, a failed dispatch is dropped."""
    pool = [_Slot("1")]
    pending = ["bad"]
    n = _dispatch_pending_to_free_slots(
        pool, pending, {"bad": _Cand("bad")}, archive=None, target=None,
        target_pdb="t", archive_root="/a", round_id=1,
        dispatch_fn=lambda *a, **k: None,
    )
    assert n == 0 and pending == [], "no retries dict → original drop behavior"


def test_missing_candidate_id_is_skipped():
    pool = [_Slot("1")]
    pending = ["ghost", "real"]
    cand_by_id = {"real": _Cand("real")}  # 'ghost' not resolvable
    n = _dispatch_pending_to_free_slots(
        pool, pending, cand_by_id,
        archive=None, target=None, target_pdb="t",
        archive_root="/a", round_id=1, dispatch_fn=_ok_dispatch,
    )
    assert n == 1
    assert pool[0].cand.candidate_id == "real"
    assert pending == []
