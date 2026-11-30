"""Fixtures and helpers that ``test_execution_files_report.py`` shares with other test modules."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from trex.execution.worker_accounting import launch_key
from trex.reporting.execution_files import collect_execution_files


def execution(root, name='one', output=None):
    worker = root / ('worker-' + name)
    worker.mkdir(parents=True, exist_ok=True)
    output = output or str(worker / 'inference' / 'native')
    Path(output).mkdir(parents=True, exist_ok=True)
    progress, log = worker / 'trex_progress.jsonl', worker / 'worker.log'
    progress.write_text('native progress is not read')
    log.write_text('native log is not read')
    launch = {'launch_id': 'L-' + name, 'tick_id': 'selection-' + name,
              'candidate_id': 'C', 'status': 'selected'}
    dispatch = {'dispatch_id': 'D-' + name, 'launch_id': launch['launch_id'],
                'tick_id': 'dispatch-' + name, 'candidate_id': 'C', 'status': 'started',
                'worker_slot': '0', 'worker_started_at': 100.0, 'output_dir': output,
                'progress_path': str(progress), 'worker_log_path': str(log)}
    key = launch_key(SimpleNamespace(tick_id=dispatch['tick_id'], cand=SimpleNamespace(candidate_id='C'),
                                    out_dir=output, slot_id=0, launched_at=100.0))
    receipt = {'worker_launch_key': key, 'candidate_id': 'C', 'started_at': 100.0,
               'observed_at': 3700.0, 'elapsed_gpu_h': 1.0, 'output_dir': output,
               'return_code': 0, 'cost_scope': 'observed_complete', 'dispatch_record': deepcopy(dispatch)}
    path = worker / 'trex_worker_state.json'
    path.write_text(json.dumps(receipt))
    result = {'result_id': 'R-' + name, 'parent_ids': ['C'], 'target_id': 'target',
              'method_family': 'complexa', 'metrics': {'iptm': 0.7},
              'gpu_h': 0.25,
              'exit_status': 'ok', 'bins': {'worker_launch_key': key, 'canonical_evaluation_class': 'strict'},
              'artifacts': {},  'tick_id': dispatch['tick_id']}
    return dispatch, launch, result, path


def collect(root, cases, **kwargs):
    return collect_execution_files(root, [c[0] for c in cases], [c[1] for c in cases],
                                   [c[2] for c in cases], [], **kwargs)
