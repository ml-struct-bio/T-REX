"""Archive append/read smoke tests."""
from __future__ import annotations
from trex.schemas import LaunchDecision
import json
from pathlib import Path
from unittest.mock import patch
import pytest
from trex.archive import Archive
from trex.schemas import HypothesisCard, LaunchDecision, ResultRecord, RuntimeBucket

from trex.tests.fixtures.archive import _result  # noqa: F401


def _hyp(hid: str, tick: int, *, status: str='active', target: str='t') -> HypothesisCard:
    return HypothesisCard(hypothesis_id=hid, tick_created=tick, evidence_refs=['e1'], description='x', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in ['proteinmpnn_redesign']])

def test_append_and_iter(tmp_path: Path):
    arc = Archive(tmp_path / 'a1')
    arc.append(_result('r1'))
    arc.append(_result('r2'))
    arc.append(_result('r3'))
    ids = [r.result_id for r in arc.iter_records(ResultRecord)]
    assert ids == ['r1', 'r2', 'r3']
    assert arc.count(ResultRecord) == 3

def test_iter_records_cache_invalidates_on_local_and_external_append(tmp_path: Path):
    root = tmp_path / 'cache_invalidate'
    arc1 = Archive(root)
    arc2 = Archive(root)
    arc1.append(_result('r1'))
    assert [r.result_id for r in arc1.iter_records(ResultRecord)] == ['r1']
    assert [r.result_id for r in arc1.iter_records(ResultRecord)] == ['r1']
    arc2.append(_result('r2'))
    assert [r.result_id for r in arc1.iter_records(ResultRecord)] == ['r1', 'r2']
    arc1.append(_result('r3'))
    assert [r.result_id for r in arc1.iter_records(ResultRecord)] == ['r1', 'r2', 'r3']

def test_operator_interruption_overlay_preserves_raw_cost_and_is_exact(tmp_path: Path):
    from dataclasses import replace
    import pytest
    from trex.evidence_reducer import _family_signals
    root = tmp_path / 'operator_stop'
    arc = Archive(root)
    original = replace(_result('worker_completion_launch_a'), metrics={}, gpu_h=0.75, exit_status='timeout', bins={'worker_launch_key': 'launch-a', 'failure_category': 'timeout'})
    arc.append(original)
    assert next(arc.iter_records(ResultRecord)).exit_status == 'timeout'
    sidecar = root / 'operator_interruptions.json'
    sidecar.write_text(json.dumps({'schema': 'trex.operator-interruptions.v1', 'entries': [{'result_id': original.result_id, 'worker_launch_key': 'launch-a', 'gpu_h': 0.75, 'source_job_id': 'old-job'}]}))
    corrected = next(arc.iter_records(ResultRecord))
    assert corrected.exit_status == 'interrupted'
    assert corrected.gpu_h == 0.75
    assert corrected.bins['archived_exit_status'] == 'timeout'
    assert corrected.bins['failure_category'] == 'operator_interrupt'
    assert 'failure_interpretation' not in corrected.bins
    health = _family_signals([corrected])['complexa_beam']
    assert health.timeouts == 0
    from trex.execution_diagnostics import with_failure_counts
    operational = with_failure_counts({}, [corrected])
    assert operational['by_family']['complexa_beam']['failure_categories'] == {}
    assert health.cumulative_gpu_h == 0.75
    assert json.loads((root / 'result_records.jsonl').read_text()).get('exit_status') == 'timeout'
    sidecar.write_text(json.dumps({'schema': 'trex.operator-interruptions.v1', 'entries': [{'result_id': original.result_id, 'worker_launch_key': 'wrong', 'gpu_h': 0.75, 'source_job_id': 'old-job'}]}))
    with pytest.raises(ValueError, match='does not match'):
        list(arc.iter_records(ResultRecord))

def test_iter_records_cache_is_mutation_isolated(tmp_path: Path):
    arc = Archive(tmp_path / 'cache_mutation')
    arc.append(_result('r1'))
    first = next(arc.iter_records(ResultRecord))
    first.bins['foldseek_su'] = 'transient_cluster'
    first.metrics['pLDDT'] = 1.0
    second = next(arc.iter_records(ResultRecord))
    assert 'foldseek_su' not in second.bins
    assert second.metrics['pLDDT'] == 85.0

def test_duplicate_result_id_is_rejected(tmp_path: Path):
    arc = Archive(tmp_path / 'dups')
    arc.append(_result('r1'))
    with pytest.raises(ValueError, match='duplicate ResultRecord.result_id'):
        arc.append(_result('r1'))

def test_iter_skips_partial_lines(tmp_path: Path):
    arc = Archive(tmp_path / 'a2')
    arc.append(_result('r1'))
    p = tmp_path / 'a2' / 'result_records.jsonl'
    p.write_text(p.read_text() + 'not-json\n')
    arc.append(_result('r2'))
    ids = [r.result_id for r in arc.iter_records(ResultRecord)]
    assert ids == ['r1', 'r2']


def test_summary_reflects_writes(tmp_path: Path):
    arc = Archive(tmp_path / 'a5')
    arc.append(_result('r1'))
    arc.append(RuntimeBucket(bucket_id='rb1', container_digest=None, ckpt_digests={}, scoring_script_digest=None, calibration_version='v1', created_at='2026-05-24T00:00:00Z'))
    arc.append(LaunchDecision(launch_id='L1', tick_id='t1', candidate_id='c1', status='selected', mode=None, system_reason='...'))
    s = arc.summary()
    assert s['result_records.jsonl'] == 1
    assert s['runtime_buckets.jsonl'] == 1
    assert s['launch_decisions.jsonl'] == 1

def test_unknown_record_type_raises(tmp_path: Path):
    arc = Archive(tmp_path / 'a6')
    with pytest.raises(TypeError):
        arc.append({'not': 'a dataclass'})


def test_complete_invalid_schema_is_rejected_without_losing_valid_rows(tmp_path):
    arc=Archive(tmp_path/'schema_rejection');arc.append(_result('r1'))
    path=arc.root/'result_records.jsonl';before=path.read_bytes();path.write_bytes(before+b'{}\n')
    with pytest.raises(ValueError,match='Invalid ResultRecord record'):
        list(arc.iter_records(ResultRecord))
    assert path.read_bytes()==before+b'{}\n'
    path.write_bytes(before+b'not-json\n')
    assert [r.result_id for r in arc.iter_records(ResultRecord)] == ['r1']
    assert arc.read_skip_counts()['result_records.jsonl:json_decode'] == 1


def test_duplicate_result_id_recheck_across_archive_instances(tmp_path: Path):
    root = tmp_path / 'dups_multi_instance'
    arc1 = Archive(root)
    arc2 = Archive(root)
    arc1.append(_result('r1'))
    arc2.append(_result('r2'))
    with pytest.raises(ValueError, match='duplicate ResultRecord.result_id'):
        arc1.append(_result('r2'))

def test_result_id_refresh_reads_only_new_archive_tail(tmp_path: Path):
    root = tmp_path / 'incremental_ids'
    arc1 = Archive(root)
    arc2 = Archive(root)
    arc1.append(_result('r1'))
    arc1.append(_result('r2'))
    arc2.append(_result('r3'))
    with patch('trex.archive.json.loads', wraps=json.loads) as loads:
        arc1.append(_result('r4'))
    assert loads.call_count == 1
    assert [r.result_id for r in arc1.iter_records(ResultRecord)] == ['r1', 'r2', 'r3', 'r4']

def test_failed_result_append_does_not_poison_in_memory_id_set(tmp_path: Path):
    arc = Archive(tmp_path / 'append_failure')
    real_append = arc._append_line
    with patch.object(arc, '_append_line', side_effect=OSError('disk error')):
        with pytest.raises(OSError, match='disk error'):
            arc.append(_result('retryable'))
    arc._append_line = real_append
    arc.append(_result('retryable'))
    assert [r.result_id for r in arc.iter_records(ResultRecord)] == ['retryable']


def test_borrowed_rows_are_not_changed_by_mutating_default_readers(tmp_path):
    arc = Archive(tmp_path / 'borrow')
    arc.append(_result('r1'))
    owned = next(arc.iter_records(ResultRecord))
    borrowed = next(arc.iter_records(ResultRecord, copy_records=False))
    owned.metrics['pLDDT'] = -1
    assert borrowed.metrics['pLDDT'] == 85
    assert next(arc.iter_records(ResultRecord, copy_records=False)) is borrowed
    assert arc.count(ResultRecord) == 1
    assert next(arc.iter_records(ResultRecord)).metrics['pLDDT'] == 85

def test_archive_replacement_with_same_size_and_mtime_invalidates_cache(tmp_path):
    import os
    arc = Archive(tmp_path / 'replace')
    arc.append(_result('r1'))
    assert next(arc.iter_records(ResultRecord)).result_id == 'r1'
    path = arc.root / 'result_records.jsonl'
    old = path.stat()
    replacement = arc.root / 'replacement'
    replacement.write_text(path.read_text().replace('"r1"', '"r2"'))
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    replacement.replace(path)
    assert next(arc.iter_records(ResultRecord, copy_records=False)).result_id == 'r2'
