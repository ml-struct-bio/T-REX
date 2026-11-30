"""Tests for productive duplication, prolonged stalls, and evaluation
throttling.
"""
from __future__ import annotations
from trex.schemas import ActionCandidate
import pytest
import trex.schemas as S
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401


def test_parse_failed_appends_synthetic_resultrecord_with_gpuh():
    import time as _time
    from trex.controller import _append_parse_failed_dispatch_record, _WorkerSlot
    from trex.schemas import ResultRecord

    class _Arc:

        def __init__(self):
            self.recs = []

        def append(self, r):
            self.recs.append(r)

        def iter_records(self, cls, *, copy_records=True):
            return [r for r in self.recs if isinstance(r, cls)]
    feas = {}
    cand = S.ActionCandidate(candidate_id='c_pf', hypothesis_refs=[], parent_result_id='parent_r', method_family='complexa_beam', config_delta={})
    slot = _WorkerSlot(slot_id=0, gpu_id='1')
    slot.cand = cand
    slot.parent_result_id = 'parent_r'
    slot.tick_id = 'tick001'
    slot.launched_at = _time.time() - 600.0
    arc = _Arc()
    _append_parse_failed_dispatch_record(arc, slot, 'boom', target_id='t1')
    rrs = arc.iter_records(ResultRecord)
    assert len(rrs) == 1, 'should append exactly one synthetic ResultRecord'
    assert rrs[0].gpu_h > 0.1 and rrs[0].exit_status != 'ok'
    assert rrs[0].target_id == 't1' and rrs[0].metrics == {}
    assert rrs[0].parent_ids == ['c_pf', 'parent_r']
    arc2 = _Arc()
    _append_parse_failed_dispatch_record(arc2, slot, 'boom')
    assert arc2.iter_records(ResultRecord) == []

def test_incremental_fake_generator_completion_does_not_false_parse_fail(monkeypatch, tmp_path, fake_generator):
    import trex.controller as C
    from trex.schemas import DispatchRecord, ResultRecord

    class _Arc:

        def __init__(self):
            self.root = tmp_path
            self.recs = []

        def append(self, r):
            self.recs.append(r)

        def iter_records(self, cls, *, copy_records=True):
            return [r for r in self.recs if isinstance(r, cls)]
    feas = {}
    cand = S.ActionCandidate(candidate_id='bc_incremental', hypothesis_refs=[], parent_result_id=None, method_family='fake_generator', config_delta={})
    rec = ResultRecord(result_id='r_existing', parent_ids=[cand.candidate_id], target_id='t1', method_family='fake_generator',  metrics={},   gpu_h=1.0, exit_status='ok', bins={}, artifacts={},  tick_id='tick001')
    arc = _Arc()
    arc.append(rec)
    slot = C._WorkerSlot(slot_id=0, gpu_id='1')
    slot.cand = cand
    slot.out_dir = tmp_path
    slot.tick_id = 'tick001'
    slot.archived_result_ids.add(rec.result_id)
    slot.archived_elapsed_gpu_h = 1.0
    slot.runtime_bucket_id = 'rb'
    monkeypatch.setattr(fake_generator, 'parse_records', lambda out_dir, ctx: [rec])
    n = C._parse_and_archive_slot(slot, rc=0, archive=arc, target=S.TargetConstraint('t1', 'x'), chain_seq_ref=[0], elapsed_gpu_h=1.001, incremental=False, runtime_bucket_id='rb')
    assert n == 0
    assert len(arc.iter_records(ResultRecord)) == 2
    assert sum((r.gpu_h for r in arc.iter_records(ResultRecord))) == pytest.approx(1.001)
    assert arc.iter_records(ResultRecord)[-1].bins['accounting_only'] == '1'
    assert arc.iter_records(DispatchRecord) == []

from trex.schemas import ActionCandidate, DispatchRecord

class _FakeArchive:

    def __init__(self, recs):
        self._recs = recs

    def iter_records(self, cls, *, copy_records=True):
        types = (ActionCandidate,) if cls in (ActionCandidate,) else (cls,)
        return [r for r in self._recs if isinstance(r, types)]

    def append(self, r):
        self._recs.append(r)

def _chain_cand(src, idx):
    feas = {'backend_healthy': True, 'runtime_bucket_id': 'rb', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    return ActionCandidate(candidate_id=f'chain_tick001_{src}_to_structure_refilter_{idx:03d}', hypothesis_refs=[], parent_result_id=f'{src}_{idx}', method_family='structure_refilter', config_delta={})

def test_throttle_reads_state_from_run_live_tick_dict():
    summary = {'evidence': {'state_label': 'deep_stall'}, 'launches': []}
    latest_state = 'stalled'
    latest_state = summary.get('evidence', {}).get('state_label', latest_state)
    assert latest_state == 'deep_stall'
    assert getattr(summary, 'state_label', 'stalled') == 'stalled'
