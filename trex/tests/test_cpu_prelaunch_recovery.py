"""Known unstarted CPU failures must release; uncertain launches must stay fenced."""
from dataclasses import replace
from types import SimpleNamespace
import sys
import time

import pytest

from trex.af2_observation import file_sha256
from trex.execution.tranche_controller import TrancheController
from trex.native import launch as native_launch
from trex.proton import adapter as proton_adapter
from trex.tests.fixtures.execution_dispatch import _candidate
from trex.tests.fixtures.sequence_tranches import make_ledger


@pytest.fixture
def cpu_attempt(tmp_path, monkeypatch):
    parent = tmp_path / 'parent.pdb'
    parent.write_text('END\n')
    authority = {'parent_ref': {'local_id': 'parent'}, 'python': sys.executable,
                 'request': {'parent_sha256': file_sha256(parent), 'cpu_threads': 4}}
    candidate = replace(_candidate('cpu'), method_family='proton_pottsmpnn_redesign',
        parent_result_id='parent', intent_contract={'proton_execution': authority})
    ledger = make_ledger(tmp_path / 'archive')
    ledger.configure_ph({'scope': 'campaign', 'gpu_h': 10., 'cpu_core_h': 40.,
                         'total_cpu_core_h': 40., 'max_gpu_fraction': 1.}, L_cpu_threads=4)
    ledger.reserve_wave(request_id='cpu', launches=[dict(candidate_id='cpu',
        native_cap_gpu_h=.1, native_max_outputs=1, native_cpu_threads=4,
        lease_expires_at=time.time()+600)])
    controller = TrancheController.__new__(TrancheController)
    controller.ledger, controller.adaptive = ledger, False
    monkeypatch.setattr('trex.proton.registry.execution_contract', lambda *args: authority)
    output = tmp_path / 'output'
    context = SimpleNamespace(candidate=candidate, output_root=output, parent_pdb=parent)
    def launch():
        return native_launch._exec_extension_async(proton_adapter.backend(), context, output, gpu_id='cpu')
    return controller, candidate, launch


@pytest.mark.parametrize('stage', ['request_write', 'command_validation', 'log_open'])
def test_known_prelaunch_failure_releases_cpu_reservation(cpu_attempt, monkeypatch, stage):
    from pathlib import Path
    from trex.native.errors import PermanentDispatchSkip
    controller, candidate, launch = cpu_attempt
    def fail(*args, **kwargs):
        raise OSError('injected prelaunch I/O failure')
    if stage == 'request_write':
        monkeypatch.setattr(proton_adapter, 'atomic_json', fail)
    elif stage == 'command_validation':
        monkeypatch.setattr(native_launch, 'validate_backend_command', fail)
    else:
        original = Path.open
        def open_file(path, *args, **kwargs):
            return fail() if path.name == 'worker.log' else original(path, *args, **kwargs)
        monkeypatch.setattr(Path, 'open', open_file)
    monkeypatch.setattr(native_launch.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not spawn'))
    with pytest.raises(PermanentDispatchSkip, match='before process creation'):
        controller.guarded_dispatch(candidate, launch)
    batch = controller.ledger.read()['batches']['cpu']
    assert batch['dispatch_state'] == 'released_unstarted'
    assert batch['batch_sealed']
    assert batch['charged_cpu_core_h'] == batch['charged_gpu_h'] == 0.
    assert batch['release']['refunded_native_cpu_core_h'] == pytest.approx(.4)
    assert controller.ledger.summary()['reserved_gpu_h'] == 0.
    controller.assert_recovery_settled()
    with pytest.raises(PermanentDispatchSkip, match='generation batch closed'):
        controller.guarded_dispatch(candidate, launch)


@pytest.mark.parametrize('stage', ['popen', 'after_popen'])
def test_uncertain_cpu_process_keeps_recovery_claim(cpu_attempt, monkeypatch, stage):
    controller, candidate, launch = cpu_attempt
    spawned = []
    def fail(*args, **kwargs):
        raise OSError('injected uncertain launch failure')
    def popen(*args, **kwargs):
        spawned.append(True)
        return SimpleNamespace(pid=12345)
    monkeypatch.setattr(native_launch.subprocess, 'Popen', fail if stage == 'popen' else popen)
    if stage == 'after_popen':
        monkeypatch.setattr(native_launch, 'print', fail, raising=False)
    with pytest.raises(OSError, match='uncertain launch failure'):
        controller.guarded_dispatch(candidate, launch)
    assert bool(spawned) == (stage == 'after_popen')
    batch = controller.ledger.read()['batches']['cpu']
    assert batch['dispatch_state'] == 'claimed'
    assert not batch['batch_sealed']
    assert controller.ledger.release_undispatchable(now=time.time()+86400) == {}
    with pytest.raises(RuntimeError, match='Unresolved dispatch claims'):
        controller.assert_recovery_settled()
