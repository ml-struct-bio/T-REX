"""Read reuse must preserve current authority and owned output isolation."""
import concurrent.futures
import json
import os
from pathlib import Path

import pytest

from trex.execution.ledger_store import JOURNAL_FILE
from trex.execution.tranches import TrancheLedger
from trex.identity import StorageWriteError
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve, row
from trex.tests.fixtures.tranche_controller import bridge, add_final


def test_read_views_reuse_one_parse_but_transactions_stay_fresh(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger.offer('g', rows=[row(ledger, 0)])
    calls = []
    original = ledger._load
    def load():
        calls.append(1)
        return original()
    monkeypatch.setattr(ledger, '_load', load)
    state = ledger.read()
    calls.clear()
    for _ in range(3):
        barrier, queue = ledger.scheduler_state()
        assert barrier == ledger._barrier(state)
        assert queue['ready'] == 1
        assert ledger.queue_state()['ready'] == 1
    assert calls == []  # the views are built from the process's committed state, not by loading the file
    oid = next(iter(state['obligations']))
    other = TrancheLedger(tmp_path)
    other.claim_evaluation(oid, token='other-writer')
    assert ledger.queue_state()['running'] == 1
    assert ledger.queue_state()['ready'] == 0
    with pytest.raises(ValueError):
        ledger.claim_evaluation(oid, token='stale-reader')
    assert other.read()['obligations'][oid]['attempts'][-1]['token'] == 'other-writer'


def test_read_view_invalidates_same_size_mtime_replacement_and_damage(tmp_path):
    ledger = make_ledger(tmp_path)
    assert ledger.barrier()['evaluator_health'] == 'healthy'
    journal = tmp_path / JOURNAL_FILE  # the committed health is in the journal line of the qualification
    stat = journal.stat()
    changed = journal.read_bytes().replace(b'"healthy"', b'"damaged"')
    assert len(changed) == stat.st_size
    replacement = tmp_path / 'replacement'
    replacement.write_bytes(changed)
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(journal)
    assert ledger.barrier()['evaluator_health'] == 'damaged'
    ledger.path.write_text('{bad json')
    with pytest.raises(ValueError):
        ledger.barrier()
    ledger.path.unlink()
    with pytest.raises(OSError):
        ledger.barrier()


def test_private_reads_and_returned_views_do_not_mutate_cached_state(tmp_path):
    ledger = make_ledger(tmp_path)
    original = ledger._read_view()
    private = ledger.read()
    private['evaluator_health'] = 'broken'
    barrier, queue = ledger.scheduler_state()
    barrier['active_obligation_ids'].append('fabricated')
    queue['running'] = 42
    assert ledger._read_view() == original
    assert ledger.barrier()['active_obligation_ids'] == []
    assert ledger.queue_state()['running'] == 0


def test_concurrent_read_views_do_not_share_mutation_authority(tmp_path):
    ledger = make_ledger(tmp_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda _: ledger.scheduler_state(), range(20)))
    assert all(r == rows[0] for r in rows)
    reserve(ledger)
    assert ledger.barrier()['open_round_ids']


def test_candidates_and_frozen_inputs_remain_owned_and_hash_checked(bridge):
    controller, candidate, _ = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
    first = controller.evaluation_candidates()[0]
    first.config_delta['source_ref']['local_id'] = 'changed'
    valid = controller.evaluation_candidates()[0]
    assert valid.config_delta['source_ref']['local_id'] == 'r'
    frozen = controller.frozen_parent(valid)
    original = frozen['file_sha256']
    frozen['file_sha256'] = 'changed'
    assert controller.frozen_parent(valid)['file_sha256'] == original
    path = controller.archive.root / 'result_records.jsonl'
    data = json.loads(path.read_text())
    data['metrics']['fabricated'] = 99
    path.write_text(json.dumps(data)+'\n')
    with pytest.raises(ValueError, match='revision'):
        controller.frozen_parent(valid)


def test_warm_view_stat_failure_remains_retryable(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    expected = ledger.scheduler_state()
    real_stat = Path.stat
    def stat(path, *args, **kwargs):
        if path == ledger.path:
            raise OSError(5, "Input/output error")
        return real_stat(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", stat)
        with pytest.raises(StorageWriteError):
            ledger.scheduler_state()
    assert ledger.scheduler_state() == expected


def test_ca_reference_memo_returns_private_copies_and_sees_rewrites(tmp_path, monkeypatch):
    import trex.af2_observation as obs
    from trex import file_memo
    from trex.tests.fixtures.export_best_n import _complex_pdb
    monkeypatch.setattr(file_memo, 'RACY_MARGIN_S', 0.0)
    monkeypatch.setattr(obs, '_CA_REFERENCE_MEMO', {})
    pdb = _complex_pdb(tmp_path / 'ref.pdb', {'A': 'GSA', 'B': 'MK'})
    first, first_map = obs.ca_reference(pdb, 'A', 'B')
    first[0, 0], first_map[0]['aa'] = 99.0, 'Z'
    second, second_map = obs.ca_reference(pdb, 'A', 'B')
    assert len(obs._CA_REFERENCE_MEMO) == 1
    assert second[0, 0] == 1.0 and second_map[0]['aa'] == 'G'
    _complex_pdb(pdb, {'A': 'GS', 'B': 'MK'})
    assert len(obs.ca_reference(pdb, 'A', 'B')[1]) == 4
