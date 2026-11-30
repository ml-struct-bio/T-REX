"""``tranche_operator.py release-claimed`` is fenced, enum-checked and one ledger mutation."""
import importlib.util
import json
import os
import socket
from pathlib import Path
import pytest
from trex.archive import Archive
from trex.execution.tranches import NEVER_STARTED_ABSENCE, never_started
from trex.schemas import DispatchRecord, WorkerProcessIdentity
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve
from trex.tests.fixtures.operator_release_claimed import ROOT, load_operator  # noqa: F401


def start_ticks(pid):
    return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])

def claimed(tmp_path, bid='g'):
    ledger = make_ledger(tmp_path)
    reserve(ledger, bid)
    ledger.dispatch_generation(bid, token=f'token:{bid}')
    return ledger

def started(tmp_path, bid='g', *, identity=None):
    Archive(tmp_path).append(DispatchRecord(dispatch_id=f'dispatch_started_{bid}', tick_id='tick001', candidate_id=bid, status='started', system_reason=None, worker_process=identity))

def release(tmp_path, basis, *extra, bid='g', gpu_h='.07'):
    return load_operator().main(['--archive-root', str(tmp_path), 'release-claimed', '--batch-id', bid, '--charged-gpu-h', gpu_h, '--process-absence', basis, *extra])

def test_operator_bases_are_an_enum_disjoint_from_never_started():
    operator = load_operator()
    assert set(operator.CLAIMED_RELEASE_ABSENCE) == {'no_started_dispatch_record', 'started_worker_fenced'}
    assert not set(operator.CLAIMED_RELEASE_ABSENCE) & NEVER_STARTED_ABSENCE

def test_reserved_launch_is_refused_and_never_charged(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    before = ledger.read()
    with pytest.raises(SystemExit, match='claimed'):
        release(tmp_path, 'no_started_dispatch_record')
    assert ledger.read() == before and (not (tmp_path / 'operator_receipts').exists())

def test_free_text_basis_is_rejected(tmp_path):
    claimed(tmp_path)
    with pytest.raises(SystemExit) as refused:
        release(tmp_path, 'never_dispatched')
    assert refused.value.code == 2

def test_claimed_launch_without_started_worker_is_charged_and_released_in_one_mutation(tmp_path):
    ledger = claimed(tmp_path)
    revision = ledger.read()['revision']
    with pytest.raises(SystemExit, match='no_started_dispatch_record'):
        release(tmp_path, 'started_worker_fenced')
    assert release(tmp_path, 'no_started_dispatch_record') == 0
    state = ledger.read()
    batch = state['batches']['g']
    assert state['revision'] == revision + 1
    assert batch['dispatch_state'] == 'released_unstarted' and batch['batch_sealed']
    assert batch['charged_gpu_h'] == pytest.approx(0.07) and state['spent_gpu_h'] == pytest.approx(0.07)
    assert batch['release']['process_absence'] == 'no_started_dispatch_record'
    assert not never_started(batch)

def test_live_started_worker_is_refused(tmp_path):
    ledger = claimed(tmp_path)
    started(tmp_path, identity=WorkerProcessIdentity(pid=os.getpid(), start_ticks=start_ticks(os.getpid()), host=socket.gethostname()))
    with pytest.raises(SystemExit, match='started_worker_fenced'):
        release(tmp_path, 'no_started_dispatch_record')
    with pytest.raises(SystemExit, match='still alive'):
        release(tmp_path, 'started_worker_fenced')
    state = ledger.read()
    assert state['batches']['g']['dispatch_state'] == 'claimed' and state['spent_gpu_h'] == 0

def test_absent_started_worker_on_this_node_is_fenced(tmp_path):
    ledger = claimed(tmp_path)
    started(tmp_path, identity=WorkerProcessIdentity(pid=os.getpid(), start_ticks=start_ticks(os.getpid()) + 1, host=socket.gethostname()))
    assert release(tmp_path, 'started_worker_fenced') == 0
    receipt = json.loads(next((tmp_path / 'operator_receipts').glob('release_claimed_*.json')).read_text())
    assert receipt['body']['fencing'] == {'dispatch_started_g': 'same_node_proc_absent'}
    assert ledger.read()['batches']['g']['release']['process_absence'] == 'started_worker_fenced'

@pytest.mark.parametrize('identity',[WorkerProcessIdentity(pid=123,start_ticks=456,host='other-node'),None])
def test_remote_or_unidentified_started_worker_needs_remote_fence(tmp_path, identity):
    ledger = claimed(tmp_path)
    started(tmp_path, identity=identity)
    with pytest.raises(SystemExit, match='remote-fence'):
        release(tmp_path, 'started_worker_fenced')
    assert ledger.read()['spent_gpu_h'] == 0
    assert release(tmp_path, 'started_worker_fenced', '--remote-fence', 'sacct: job 1 COMPLETED') == 0
    assert ledger.read()['batches']['g']['dispatch_state'] == 'released_unstarted'

def test_ledger_validates_before_settling_a_release_charge(tmp_path):
    ledger = claimed(tmp_path)
    for kwargs in ({'token': None, 'process_absence': 'no_started_dispatch_record'}, {'token': 'token:g', 'process_absence': 'never_dispatched'}, {'token': 'other', 'process_absence': 'started_worker_fenced'}):
        with pytest.raises(ValueError):
            ledger.release_unstarted('g', reason='fixture', cumulative_gpu_h=0.05, **kwargs)
    state = ledger.read()
    assert state['spent_gpu_h'] == 0 and state['batches']['g']['charged_gpu_h'] == 0
    assert state['batches']['g']['dispatch_state'] == 'claimed'
