"""Retire family cost display while protecting global live-cost reconciliation."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from trex import controller
from trex.execution import worker_accounting
from trex.schemas import ResultRecord
from trex.tests.work_record_fixtures import snapshots


def test_global_total_includes_unsettled_workers_without_a_family_cost_copy(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    pool, pending, candidates = snapshots()
    finished = SimpleNamespace(busy=True, gpu_id='2', launched_at=100.,
        final_elapsed_gpu_h=.5, archived_elapsed_gpu_h=.1)
    cpu = SimpleNamespace(busy=True, gpu_id='cpu', launched_at=100.,
        final_elapsed_gpu_h=None, archived_elapsed_gpu_h=0.)
    assert worker_accounting.inflight_gpu_h([*pool, finished, cpu], 1000.) == pytest.approx(.75)

    def must_not_compute_cost(*args):
        raise AssertionError('Family load must not recompute the retired cost display')
    monkeypatch.setattr(worker_accounting, 'slot_inflight_gpu_h', must_not_compute_cost)
    original = deepcopy(candidates)
    snapshot = controller._current_work_snapshot(pool, pending, candidates)
    from trex.tick.archive_snapshot import build_work_records
    from trex.work_records import family_load
    rows = family_load(SimpleNamespace(execution_realization={"work_records": build_work_records(list(candidates.values()), [], current_work=snapshot)}))
    assert rows == {'complexa_beam': {'running': 1, 'queued': 1},
                    'rfd4_proteina': {'running': 1, 'queued': 0}}
    assert candidates == original


def test_archiving_cost_moves_the_same_amount_between_components_without_double_counting():
    slot = SimpleNamespace(busy=True, gpu_id='0', launched_at=1.,
        final_elapsed_gpu_h=None, archived_elapsed_gpu_h=.75)
    tail = worker_accounting.slot_inflight_gpu_h(slot, 7201.)
    assert tail == 1.25 and slot.archived_elapsed_gpu_h + tail == 2.
    slot.archived_elapsed_gpu_h = 2.
    slot.final_elapsed_gpu_h = 2.
    # Settlement delay after the actual end cannot extend the cost.
    tail = worker_accounting.slot_inflight_gpu_h(slot, 10801.)
    assert tail == 0. and slot.archived_elapsed_gpu_h + tail == 2.


def test_global_snapshot_cost_and_since_su_survive_result_settlement(tmp_path):
    from trex.tests.fixtures.tick_since_last_su_anchor import _Run
    run = _Run(tmp_path / 'archive')
    run.add('strict-first', 'su-one', gpu_h=.25)
    first = run.tick(1)
    assert first.inflight_gpu_h == 0. and first.gpu_h_since_last_su == 0.
    running = run.tick(2, inflight=.5)
    assert running.inflight_gpu_h == running.gpu_h_since_last_su == .5
    run.arc.append(ResultRecord('nonstrict', [], 't1', 'complexa_beam',
        {'pLDDT': 50., 'iPAE': .5, 'binder_scRMSD': 3.}, .5, 'ok'))
    settled = run.tick(3, inflight=0.)
    assert settled.inflight_gpu_h == 0.
    assert settled.recorded_gpu_h_total == .75 and settled.gpu_h_since_last_su == .5
    assert settled.run_su_count == running.run_su_count == 1
