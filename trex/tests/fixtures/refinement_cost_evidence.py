"""Fixtures and helpers that ``test_refinement_cost_evidence.py`` shares with other test modules."""
from __future__ import annotations

import json
from pathlib import Path
from trex.evidence import refinement_cost as rc
from trex.schemas import DispatchRecord


def _caps(evidence=True):
    from trex.methods.official_defaults import view
    caps = {}
    for family in rc.FINAL_COUNT_FACTORS:
        caps[family] = {'executable': True, 'omitted_parameter_defaults': view(family)}
    if evidence:
        caps['complexa_beam']['runtime_evidence'] = {'observations': [{'job_id': 'job-0002', 'outcome': 'L74-113: 16 finals, 14 unique with L', 'worker_gpu_h': 1.062}]}
        caps['complexa_mcts']['runtime_evidence'] = {'observations': [{'outcome': 'L77-118: 4 finals, 4 unique with L', 'worker_gpu_h': 5.054}, {'outcome': 'L72-119: 4 finals, 4 unique with L (0ab103e)', 'worker_gpu_h': 4.733}]}
    caps['proteinmpnn_redesign'] = {'executable': True}
    return caps


def _launch(root: Path, cid: str, family: str, *, config, gpu_h, refined=(), rc_code=0, enabled=None, dispatch_id=None, started=100.0, state_dispatch=None):
    d = root / cid
    d.mkdir(parents=True)
    log = ''.join((f'[t] INFO     Refined sample {i + 1}/{len(refined)}   sequence_hallucination.py:326\n                             in {s}s\n' for (i, s) in enumerate(refined)))
    (d / 'worker.log').write_text('search ...\n' + log)
    state = {'candidate_id': cid, 'started_at': started, 'elapsed_gpu_h': gpu_h, 'dispatch_record': {'dispatch_id': state_dispatch or dispatch_id or f'd_{cid}'}}
    if rc_code is not None:
        state['return_code'] = rc_code
    (d / 'trex_worker_state.json').write_text(json.dumps(state))
    (d / 'launch_configuration.json').write_text(json.dumps({'candidate_id': cid, 'effective_config': config, 'phase_workload': {'refinement_enabled': bool(refined) if enabled is None else enabled}}))
    return DispatchRecord(dispatch_id=dispatch_id or f'd_{cid}', tick_id='t', candidate_id=cid, status='started', method_family=family, worker_started_at=started, progress_path=str(d / 'trex_progress.jsonl'))
