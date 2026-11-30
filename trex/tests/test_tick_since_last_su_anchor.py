"""One anchor for both "since last SU" evidence fields.

``gpu_h_since_last_su`` and ``ticks_since_last_su`` count from the last
strict record that founded a new structural cluster under the current clustering, or from the
tick the SU high-water mark rose; a reclustering decrease alone does not reset progress. The
tick field counts from the evidence tick that first observed that record, not from the record's
launch tick: the anchor each evidence row records (see test_tick_recorded_su_anchor), or, for
an anchor older than the previous row's, the earliest earlier evidence whose completed worker GPU-h
covers the record's GPU-h anchor (see test_tick_unrecorded_su_anchor_dating). ``gpu_h_since_last_su``
and every deterministic consumer of it do not depend on the tick rule.

CPU-only fixtures. SU keys are the archived ``foldseek_su`` bins; a reclustering is simulated by
re-keying records as the tick reads them (``_Run.rekey``). Every GPU-h is a multiple of 1/4, so
the GPU-h values are exact.
"""
import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from trex.archive import Archive
from trex.live_tick import (
    LiveTickConfig,
)
from trex.tests.fixtures.evidence_quality import _record_evidence_tick as run_live_tick
from trex.output_identity import prepare_archive_results
from trex.tests.fixtures.provided_clusters import provided_clustering
from trex.schemas import EvidenceSummary, ResultRecord, TargetConstraint
from trex.tests.fixtures.live_tick import _canonical_refilter, _planner_ok, _result, _sup_ok, STRUCTURAL_PAIR

from trex.tests.fixtures.tick_since_last_su_anchor import TARGET, _Run  # noqa: F401


# --------------------------------------------------------------------------- scenarios

def _recovery(root):
    """(a) 10 SU; a reclustering merges two (9); a new design founds a cluster (10 again)."""
    run = _Run(root)
    for i in range(10):
        run.add(f"r{i}", f"su{i}")                       # 2.5 GPU-h, first observed at tick 1
    run.tick(1)
    run.rekey["r9"] = "su8"                              # 10 -> 9, the high-water mark stays 10
    run.tick(2)
    run.add("new", "su_new", gpu_h=.5, tick="tick002")    # launched at tick 2, founds a cluster
    run.tick(3)                                          # 9 -> 10: no rise of the high-water mark
    run.tick(4, inflight=.5)
    run.add("dup", "su0", tick="tick004")                 # joins r0's cluster: founds nothing
    run.tick(5)
    return run


def _late_observed(root):
    """(b) A record launched at tick 1 whose SU is first observed at tick 2."""
    run = _Run(root)
    run.add("rf1", "suA")
    run.tick(1)
    run.add("rf2", "suB", tick="tick001")
    run.tick(2)
    run.tick(3, inflight=.75)
    return run


def _fluctuation(root):
    """(c) 10 -> 9 -> 10 by reclustering alone; the only new record joins an old cluster."""
    run = _Run(root)
    for i in range(10):
        run.add(f"r{i}", f"su{i}")
    run.tick(1)
    run.rekey["r9"] = "su8"                              # 10 -> 9
    run.tick(2)
    del run.rekey["r9"]                                  # 9 -> 10: the same records split again
    run.add("dup", "su0", tick="tick002")
    run.tick(3)
    run.tick(4, inflight=.5)
    return run


def _split(root):
    """(c) A reclustering splits an old record into its own cluster: the high-water mark rises."""
    run = _Run(root)
    for i in range(10):
        run.add(f"r{i}", f"su{i}")
    run.add("twin", "su0")                               # r0's cluster under the first clustering
    run.tick(1)
    run.rekey["twin"] = "su_twin"                        # 10 -> 11: the high-water mark rises
    run.tick(2)
    run.tick(3, inflight=.5)
    return run


def _first_tick(root):
    """(d) The first evidence this archive records is tick 3; both records launched at tick 1."""
    run = _Run(root)
    run.add("rf1", "suA")
    run.add("rf2", "suB")
    run.tick(3, inflight=.5)
    run.tick(4)
    return run


def _first_tick_without_su(root):
    """(d) No strict record yet: both fields count from the run start (0 GPU-h, tick 0)."""
    run = _Run(root)
    run.arc.append(dataclasses.replace(
        _result("g1", pLDDT=None, iPAE=None, scRMSD=None, family="complexa_beam"), gpu_h=.25))
    run.tick(1, inflight=.5)
    run.tick(2)
    return run


def _legacy(root):
    """(e) Scenario (b) where the earlier evidence was written without recorded_gpu_h_total or a
    recorded anchor."""
    source = _late_observed(root / "source")
    run = _Run(root / "legacy")
    for result in source.arc.iter_records(ResultRecord):
        run.arc.append(result)
    for evidence in source.evidence[:2]:
        run.arc.append(dataclasses.replace(evidence, recorded_gpu_h_total=None, su_anchor_result_id=None,
                                           su_anchor_tick=None))
    run.tick(3, inflight=.75)
    return run


SCENARIOS = {"recovery": _recovery, "late_observed": _late_observed, "fluctuation": _fluctuation,
             "split": _split, "first_tick": _first_tick, "first_tick_without_su": _first_tick_without_su,
             "legacy": _legacy}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return {name: build(tmp_path_factory.mktemp(name)) for name, build in SCENARIOS.items()}


# --------------------------------------------------------------------------- (a)-(e) ticks_since_last_su

def test_a_a_new_founding_record_after_a_merge_resets_ticks_with_gpu_h(runs):
    run = runs["recovery"]
    assert [e.run_su_count for e in run.evidence] == [10, 9, 10, 10, 10]
    assert [e.run_su_hwm_delta for e in run.evidence] == [10, 0, 0, 0, 0]   # 9 -> 10 is no rise
    # Tick 3 observed the new founding record: both fields reset there and count from it.
    assert run.gpu_h() == [0., .25, 0., .5, .25]
    # The merge at tick 2 makes r8, older than tick 1's anchor r9, the archive-last founder: tick 1
    # observed it (its GPU-h total covers r8), so tick 2 counts 1 with gpu_h.
    assert run.ticks() == [0, 1, 0, 1, 2]


def test_a_record_launched_at_tick_1_counts_from_tick_2_that_observed_it(runs):
    run = runs["late_observed"]
    assert [e.run_su_hwm_delta for e in run.evidence] == [1, 1, 0]
    assert run.ticks() == [0, 0, 1]  # from the observing tick, not the launch tick


def test_a_pure_count_fluctuation_does_not_reset_ticks(runs):
    run = runs["fluctuation"]
    assert [e.run_su_count for e in run.evidence] == [10, 9, 10, 10]
    # The 9 -> 10 split and the duplicate reset nothing: r9, the anchor tick 1 recorded, is the
    # anchor again from tick 3. The merge at tick 2 makes the older r8 the anchor, observed at
    # tick 1.
    assert run.ticks() == [0, 1, 2, 3]


def test_a_reclustering_rise_resets_only_its_own_tick_like_gpu_h(runs):
    """The split raises the high-water mark at tick 2, so both fields are 0 there.
    It founds nothing new: at tick 3 both count again from the founding record
    (``gpu_h_since_last_su`` is measured from that record's GPU-h). The tick that first
    observed that record as the anchor is tick 2, whose evidence records it: the split makes
    ``twin``, archived AFTER tick 1's anchor r9, the archive-last founder, and a newer anchor is
    dated to the tick that first records it. Tick 1 saw twin only as a non-founder; dating it to
    tick 1 would need the GPU-h coverage rule, which does not apply to a newer anchor: the
    zero-GPU-h founder (test_tick_recorded_su_anchor) has the same anchor position and GPU-h
    totals and must count from its own tick."""
    run = runs["split"]
    assert [e.run_su_count for e in run.evidence] == [10, 11, 11]
    assert [e.run_su_hwm_delta for e in run.evidence] == [10, 1, 0]
    assert run.ticks() == [0, 0, 1]


def test_the_first_tick_observes_its_records_itself(runs):
    assert runs["first_tick"].ticks() == [0, 1]


def test_the_first_tick_without_su_counts_from_the_run_start(runs):
    assert runs["first_tick_without_su"].ticks() == [1, 2]


def test_evidence_without_recorded_gpu_h_total_counts_from_the_founder_launch_tick(runs):
    # It cannot say which tick observed the record: the record's launch tick stands.
    assert runs["legacy"].ticks() == [2]


def test_the_observing_tick_is_the_earliest_evidence_that_covers_the_anchor():
    from trex.tick.evidence import _anchor_observed_tick

    def ev(tick_id, total):
        return SimpleNamespace(tick_id=tick_id, recorded_gpu_h_total=total)

    history = [ev("tick003", 1.0), ev("tick004", 2.0), ev("tick005_control", 3.0)]
    observed = lambda anchor, rows=history: _anchor_observed_tick(  # noqa: E731
        rows, anchor_gpu_h=anchor, current_tick=6, founder_tick=2)
    assert [observed(a) for a in (.5, 1.0, 1.5, 3.0, 3.5)] == [3, 3, 4, 5, 6]  # 3.5: tick 6 itself
    assert observed(1.0 + 1e-12) == 3  # floating-point sums of the same records still match
    assert observed(2.0, [ev("tick003", None), *history[1:]]) == 2  # a row without a GPU-h total before it
    assert observed(2.0, [*history[:2], ev("tick005", None)]) == 4  # a row without a GPU-h total after it
    assert observed(.5, [ev("probe003", 1.0)]) == 2  # no tick number: the founder tick
    assert observed(.5, []) == 6  # first tick: this tick observed it


# --------------------------------------------------------------------------- (f) gpu_h values

GPU_H = {"recovery": [0., .25, 0., .5, .25], "late_observed": [0., 0., .75],
         "fluctuation": [0., .25, .25, .75], "split": [.25, 0., .5], "first_tick": [.5, 0.],
         "first_tick_without_su": [.75, .25], "legacy": [.75]}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_gpu_h_since_last_su_is_unchanged(runs, name):
    assert runs[name].gpu_h() == GPU_H[name]  # exact
