"""Fixtures and helpers that ``test_tranches_ledger_liveness.py`` shares with other test modules."""

import os
import subprocess
import sys
from pathlib import Path
from trex.identity import digest
from trex.observations import ledger as observation_ledger
from trex.tests.fixtures.tranche_controller import add_final, bridge


def add_observation(ledger, batch_id, row_, *, hypothesis_id=None, hypothesis_ref=None, key='k', cost_lane=None):
    frozen = {'path': '/x.pdb', 'file_sha256': digest('x'), 'reference_path': '/x.pdb', 'reference_sha256': digest('x'), 'source_ref': row_['source_ref']}

    def apply(state):
        return observation_ledger.add(state, request_key=digest(key), kind='mouse_refold', protocol_id='mouse_af2_refold', protocol_spec_sha256=digest('spec'), molecule_key=row_['molecule_key'], batch_id=batch_id, input_ref=row_['source_ref'], frozen=frozen, request_identity={'k': key}, execution_family='observation_af2', attempt_cap_gpu_h=0.01, max_attempts=2, barrier_contract='advisory_non_blocking', alias=digest(['alias', hypothesis_id]), request={'request_id': f'q:{hypothesis_id}', **({'hypothesis_id': hypothesis_id} if hypothesis_id else {}), **({'hypothesis_ref': hypothesis_ref} if hypothesis_ref is not None else {})}, cost_lane=cost_lane)
    return ledger._mutate('test_observation', {'key': key, 'h': hypothesis_id}, apply)


def degraded_without_L(bridge):
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    oid = next(iter(controller.ledger.read()['obligations']))
    for token in ('a1', 'a2'):
        controller.ledger.claim_evaluation(oid, token=token)
        controller.ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=0.001, failure_reason='io', failure_class='io')
    assert controller.ledger.read()['evaluator_health'] == 'degraded'
    return oid


def canary_input(controller, pdb):
    from trex.af2_observation import file_sha256
    frozen = controller._freeze(pdb)
    return {'path': str(frozen), 'file_sha256': file_sha256(frozen), 'reference_path': str(frozen), 'reference_sha256': file_sha256(frozen), 'qualification_receipt_sha256': digest('q')}


def dead_process():
    proc = subprocess.Popen([sys.executable, '-c', 'pass'])
    stat = Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')', 1)[1].split()
    identity = {'pid': proc.pid, 'start_ticks': int(stat[19]), 'node': os.uname().nodename, 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    proc.wait()
    return identity


def live_process():
    stat = Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': os.getpid(), 'start_ticks': int(stat[19]), 'node': os.uname().nodename, 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
