"""Real CPU preparation wrapper, synthetic native runner; no GPU/provider work."""
import json
import os
import signal
import time
from trex.execution import cutoff
from trex.proton import preparation
from trex.tests.fixtures.tranche_loop_async import harness
from trex.tests.fixtures.proton_lane_failure_boundaries import build_trimer, admit_parents, proton_python, lane_available


def test_cutoff_does_not_claim_closed_with_running_cpu_preparation(tmp_path, monkeypatch, harness):
    adapter, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(adapter, target, binder, tmp_path, ['parent'])
    proton_python(adapter, tmp_path, behavior={'mode': 'sleep', 'seconds': 2})
    lane_available(monkeypatch)
    adapter.config['completion_policy'] = cutoff.POLICY
    launched = preparation.service(adapter)
    assert launched['status'] == 'launched', launched
    job_id = launched['job_id']
    proc = preparation._PROCS[job_id]
    directory = preparation._jobs_root(adapter) / job_id
    try:
        until = time.monotonic() + 20
        while not (directory / 'started.json').exists() and time.monotonic() < until:
            time.sleep(.05)
        assert (directory / 'started.json').exists()
        assert proc.poll() is None
        loop = harness.make('async')
        loop.archive, loop.target, loop.tranches = adapter.archive, adapter.target, adapter
        receipt = loop.close_allocation(deadline=time.time()+60, reason='review_cutoff')
        first = cutoff.read(adapter.archive.root)
        active_at_cutoff = proc.poll() is None
        charge_id = 'center_preparation:' + job_id
        charge_at_cutoff = adapter.ledger.read()['ph_auxiliary_costs'][charge_id]['status']
        proc.wait(timeout=20)
        preparation.service(adapter)  # Existing settlement of the already-authorized job.
        after = cutoff.read(adapter.archive.root)
        print(json.dumps({'active_at_cutoff': active_at_cutoff,
            'charge_at_cutoff': charge_at_cutoff,
            'cutoff_before_settlement': first['status'],
            'reported_unresolved': receipt['unresolved_workers'],
            'charge_after_settlement': adapter.ledger.read()['ph_auxiliary_costs'][charge_id]['status'],
            'cutoff_after_settlement': after['status']}, sort_keys=True))
        assert not active_at_cutoff or receipt['status'] != 'closed', (
            'Cutoff claims closed with a running Proton CPU preparation and reserved/unsettled cost')
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        preparation._PROCS.pop(job_id, None)
