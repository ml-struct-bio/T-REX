"""An SU anchor no earlier evidence row recorded is dated by its archive position against the
anchor P that the previous row recorded.

``ticks_since_last_su`` counts from the same record anchor as ``gpu_h_since_last_su`` (the
archive-last strict record that founded a cluster under the current clustering, or an SU
high-water-mark rise), from the evidence tick that first observed that anchor. A reclustering
merge can make an OLDER record the archive-last founder; dating every unrecorded anchor to the
tick that first recorded it would then drop the tick count to 0 while ``gpu_h_since_last_su``
keeps counting from that older record. So an anchor after P in archive order is newly observed
(this tick), and an anchor before P was observed earlier, so it is dated by the GPU-h coverage
rule, which is exact without proton blinding. ``gpu_h_since_last_su`` does not depend on this
dating. CPU-only fixtures; every GPU-h is a multiple of 1/4 (exact).
"""
import dataclasses
from unittest.mock import patch

import pytest

from trex.archive import Archive
from trex.live_tick import (
    LiveTickConfig,
)
from trex.tests.fixtures.evidence_quality import _record_evidence_tick as run_live_tick
from trex.output_identity import prepare_archive_results
from trex.tests.fixtures.provided_clusters import provided_clustering
from trex.schemas import EvidenceSummary, TargetConstraint
from trex.tests.fixtures.live_tick import _canonical_refilter, _planner_ok, _result, _sup_ok, STRUCTURAL_PAIR

TARGET = TargetConstraint(target_id="t1", target_class="test")


class _Run:
    """One archive. ``rekey`` maps result_id -> the SU key the current clustering assigns (a
    reclustering); ``hidden`` result_ids are withheld from the tick, as proton blinding withholds them."""

    def __init__(self, root):
        self.arc = Archive(root)
        self.rekey: dict[str, str] = {}
        self.hidden: set[str] = set()
        self.gpu_h_by_id: dict[str, float] = {}  # archive order
        self.evidence: list[EvidenceSummary] = []

    def add(self, rid, su, *, gpu_h=.25, tick="tick001"):
        self.arc.append(_canonical_refilter(rid, su_bin=su, gpu_h=gpu_h, tick=tick))
        self.gpu_h_by_id[rid] = gpu_h

    def add_plain(self, rid, gpu_h):
        self.arc.append(dataclasses.replace(_result(rid, pLDDT=None, iPAE=None, scRMSD=None, family="complexa_beam"),
                                            gpu_h=gpu_h))
        self.gpu_h_by_id[rid] = gpu_h

    @patch.dict("os.environ", STRUCTURAL_PAIR)
    def tick(self, number, *, inflight=0.):
        rekey, hidden = dict(self.rekey), set(self.hidden)

        def prepared(records, root):
            rows = [row for row in prepare_archive_results(records, root) if row.result_id not in hidden]
            for row in rows:
                if row.result_id in rekey:
                    row.bins["foldseek_su"] = rekey[row.result_id]
            return rows

        with patch("trex.live_tick.prepare_archive_results", prepared),\
             patch("trex.live_tick.cluster_evidence_results", side_effect=provided_clustering),\
             patch("trex.live_tick.call_planner", return_value=_planner_ok()),\
             patch("trex.live_tick.call_supervisor", return_value=_sup_ok()):
            run_live_tick(self.arc, TARGET, tick_id=f"tick{number:03d}", tick_id_int=number,
                          elapsed_wall_h=float(number), remaining_wall_h=48., cfg=LiveTickConfig(),
                          inflight_gpu_h=inflight)
        self.evidence.append(list(self.arc.iter_records(EvidenceSummary))[-1])
        return self.evidence[-1]

    def ticks(self):
        return [e.ticks_since_last_su for e in self.evidence]

    def gpu_h(self):
        return [e.gpu_h_since_last_su for e in self.evidence]

    def anchors(self):
        return [(e.su_anchor_result_id, e.su_anchor_tick) for e in self.evidence]

    def cumulative_gpu_h_through(self, rid):
        total = 0.
        for result_id, gpu_h in self.gpu_h_by_id.items():
            total += gpu_h
            if result_id == rid:
                return total
        raise KeyError(rid)


def _merge_back(root):
    """b and c found clusters together (c is the anchor); a reclustering later merges c into b's
    cluster, so the OLDER b, which no evidence row ever recorded as the anchor, becomes the
    archive-last founder. No blinding."""
    run = _Run(root)
    run.add("a", "suA")
    run.tick(1)
    run.add_plain("g1", 1.)
    run.tick(2)
    run.add("b", "suB", tick="tick002")   # launched at tick 2, first observed at tick 3
    run.add("c", "suC", tick="tick002")
    run.tick(3)                          # 1 -> 3: the high-water mark rises
    run.add_plain("g2", 1.)
    run.tick(4)
    run.add_plain("g3", 1.)
    run.tick(5)
    run.rekey["c"] = "suB"               # the merge: 3 -> 2, the high-water mark stays 3
    run.tick(6)
    run.tick(7, inflight=.5)
    run.add("d", "suD", tick="tick007")   # a NEWER founder after the merge: 2 -> 3, no rise
    run.tick(8)
    return run


def _previous_anchor_withheld(root):
    """The previous row's anchor b is withheld at tick 3, so x, which no row recorded, becomes the
    archive-last founder while P is absent from this tick's archive order (documented choice:
    treated as newer)."""
    run = _Run(root)
    run.add("a", "suA")
    run.add("x", "suX")
    run.add("b", "suB")
    run.tick(1)
    run.add_plain("g", 1.)
    run.tick(2)
    run.hidden = {"b"}
    run.tick(3)
    run.tick(4)
    return run


SCENARIOS = {"merge_back": _merge_back, "previous_anchor_withheld": _previous_anchor_withheld}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return {name: build(tmp_path_factory.mktemp(name)) for name, build in SCENARIOS.items()}


def test_an_anchor_moved_back_by_a_merge_counts_from_its_observation_like_gpu_h(runs):
    run = runs["merge_back"]
    assert [e.run_su_count for e in run.evidence] == [1, 1, 3, 3, 3, 2, 2, 3]
    assert [e.run_su_hwm_delta for e in run.evidence] == [1, 0, 2, 0, 0, 0, 0, 0]
    # Tick 6: the merge makes b the anchor. gpu_h counts the 2.25 GPU-h archived after b (c, g2, g3);
    # tick 3 first observed b (its total 1.75 covers b's 1.5; b was launched at tick 2), so the tick
    # count continues from tick 3.
    assert run.gpu_h() == [0., 1., 0., 1., 2., 2.25, 2.75, 0.]
    assert run.ticks() == [0, 1, 0, 1, 2, 3, 4, 0]
    # Tick 8: d is after b, the previous row's anchor, so tick 8 observed it (both fields reset).
    assert run.anchors() == [("a", 1), ("a", 1), ("c", 3), ("c", 3), ("c", 3), ("b", 3), ("b", 3), ("d", 8)]


def test_without_blinding_both_fields_count_from_one_anchor_dated_by_coverage(runs):
    """Every row whose high-water mark did not rise: gpu_h counts from the recorded anchor's
    cumulative GPU-h, and the recorded anchor tick is the earliest earlier row whose total covers it
    (the GPU-h coverage rule; exact without blinding), so the two fields never disagree on the anchor."""
    run = runs["merge_back"]
    for index, row in enumerate(run.evidence):
        if index and row.run_su_hwm_delta:
            continue  # a rise resets both at its own tick only
        anchor_gpu_h = run.cumulative_gpu_h_through(row.su_anchor_result_id)
        assert row.gpu_h_since_last_su == row.recorded_gpu_h_total + row.inflight_gpu_h - anchor_gpu_h
        tick = int(row.tick_id[4:])
        covering = [int(e.tick_id[4:]) for e in run.evidence[:index] if e.recorded_gpu_h_total >= anchor_gpu_h]
        assert row.su_anchor_tick == (covering[0] if covering else tick)
        assert row.ticks_since_last_su == tick - row.su_anchor_tick


def test_an_anchor_whose_previous_anchor_left_the_archive_order_is_newly_observed(runs):
    """P (b) is not in this tick's results, so x cannot be placed against it: it counts as newer and
    tick 3 observed it (the GPU-h coverage rule would date it to tick 1)."""
    run = runs["previous_anchor_withheld"]
    assert run.anchors() == [("b", 1), ("b", 1), ("x", 3), ("x", 3)]
    assert run.ticks() == [0, 1, 0, 1]
    assert run.gpu_h() == [0., 1., 1., 1.]  # g follows x in archive order


# The GPU-h field does not depend on the tick dating (exact values).
GPU_H = {"merge_back": [0., 1., 0., 1., 2., 2.25, 2.75, 0.], "previous_anchor_withheld": [0., 1., 1., 1.]}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_gpu_h_since_last_su_is_unchanged(runs, name):
    assert runs[name].gpu_h() == GPU_H[name]
