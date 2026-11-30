"""Same-binder target-panel predictions: raw, state-specific evidence, never binding verdicts."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from itertools import product
from pathlib import Path
import statistics

import numpy as np

from ..identity import digest, atomic_json, storage_write
from ..methods.contracts import read_protein, residues, sequence, inside
from .identity import r_sequence_input
from .backends import _sha, runtime_file_sha256

PID = 'protenix_target_comparison'
SCHEMA = 'trex.target-panel.v1'
INTERPRETATION = (
    'Same binder, matched predictor/model/seed settings across authored target states. '
    'Confidence-ranked poses are ensembles, not independent binders; rank across states is not pose correspondence. '
    'Confidence, contacts and their differences are computational diagnostics, not KD, no binding or specificity. '
    'Missing or invalid predictions do not support selectivity. State-specific limitations are authored in the target panel.')


def validate_panel(panel):
    if not isinstance(panel, dict) or panel.get('schema') != SCHEMA:
        raise ValueError('Target panel requires trex.target-panel.v1')
    states = panel.get('states')
    if not isinstance(states, list) or len(states) < 2:
        raise ValueError('A comparison panel needs at least two explicit states')
    ids = set()
    for state in states:
        sid = state.get('id')
        if not isinstance(sid, str) or not re.fullmatch('[a-z][a-z0-9_]*', sid) or sid in ids:
            raise ValueError('Target panel state IDs must be distinct safe identifiers')
        ids.add(sid)
        if state.get('role') not in {'on_target', 'counter_target'} or not state.get('scope') or not state.get('note'):
            raise ValueError('Each target state needs role, scope and model limitations')
        chains = state.get('chains')
        if (not isinstance(chains, list) or not chains or len(chains) >= 26
                or any(not isinstance(c, list) or len(c) != 2 or not isinstance(c[0], str)
                       or len(c[0]) != 1 or not isinstance(c[1], str)
                       or not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+', c[1]) for c in chains)
                or len({c[0] for c in chains}) != len(chains)):
            raise ValueError('Target state requires ordered distinct physical protein chains')
        source = state.get('source') or {}
        path = Path(source.get('path', ''))
        if not path.is_absolute() or not path.is_file() or _sha(path) != source.get('sha256'):
            raise ValueError('Target state structure source missing or changed')
        model = read_protein(path)
        actual = [[c.id, sequence(c)] for c in model if residues(c)]
        if actual != chains:
            raise ValueError('Target state sequences differ from their structure source')
    reference = panel.get('reference_state')
    positive = [s['id'] for s in states if s['role'] == 'on_target']
    if positive != [reference]:
        raise ValueError('Target panel needs one explicit on-target reference state')
    return panel


def panel_view(panel):
    return {'reference_state': panel['reference_state'],
            'states': [{k: s[k] for k in ('id', 'role', 'scope', 'note')} for s in panel['states']],
            'interpretation': INTERPRETATION}


def freeze(panel, positive_sequence_input, runtime, models):
    from .protenix import validate_runtime
    validate_panel(panel)
    positive = next(s for s in panel['states'] if s['id'] == panel['reference_state'])
    if [s for _, s in positive['chains']] != [s for _, s in positive_sequence_input['chains'][:-1]]:
        raise ValueError('Target-panel reference must match the campaign physical target chains')
    binder = positive_sequence_input['chains'][-1][1]
    result = copy.deepcopy(panel)
    for state in result['states']:
        seq, labels = r_sequence_input([c for c, _ in state['chains']],
                                       [s for _, s in state['chains']], binder)
        validate_runtime(runtime, seq, models, protocol_id=PID)
        msas = {hashlib.sha256(s.encode()).hexdigest(): runtime_file_sha256(
            runtime['target_msas'][hashlib.sha256(s.encode()).hexdigest()]) for _, s in state['chains']}
        seq['msa'] = {'target_by_sequence': msas, 'binder': 'single_sequence'}
        state.update(sequence_input=seq, target_chains=labels['target_labels'],
                     binder_chain=labels['binder_label'], chain_labels=labels)
    return result


def state_inputs(frozen):
    """The unchanged Protenix worker input for each panel member."""
    panel = frozen['target_panel']
    validate_panel(panel)
    positive_binder = frozen['sequence_input']['chains'][-1][1]
    for state in panel['states']:
        if state['sequence_input']['chains'][-1][1] != positive_binder:
            raise ValueError('Target panel changes the binder sequence')
        expected, labels = r_sequence_input([c for c, _ in state['chains']],
                                            [s for _, s in state['chains']], positive_binder)
        if (state['sequence_input']['chains'] != expected['chains'] or state['target_chains'] != labels['target_labels']
                or state['binder_chain'] != labels['binder_label']):
            raise ValueError('Frozen target-panel chain identity changed')
        yield state, {**{k: v for k, v in frozen.items() if k != 'target_panel'},
                      **{k: state[k] for k in ('sequence_input', 'target_chains', 'binder_chain', 'chain_labels')}}


def _state_failure(child, exc, root):
    """Record the existing failure class and exact native log, when available."""
    import subprocess
    from types import SimpleNamespace
    from .evaluation import EvaluationFailure, classify_evaluation_failure
    files = {str(child.relative_to(root)): _sha(child)}
    details = {}
    native_log = child.parent / 'worker.log'
    if isinstance(exc, subprocess.CalledProcessError):
        # Native commands already bind the model/seed and corresponding log name.
        try:
            for command in sorted(child.parent.glob('*_command.json')):
                if json.loads(command.read_text()).get('argv') == exc.cmd:
                    native_log = command.with_name(command.name.removesuffix('_command.json') + '.log')
                    files[str(command.relative_to(root))] = _sha(command)
                    if native_log.is_file():
                        files[str(native_log.relative_to(root))] = _sha(native_log)
                        with native_log.open('rb') as handle:
                            handle.seek(0, 2)
                            handle.seek(max(0, handle.tell() - 65536))
                            details['log_excerpt'] = handle.read(65536).decode('utf-8', errors='replace')[-500:]
                        details['native_log'] = str(native_log.relative_to(root))
                    break
        except (OSError, ValueError, TypeError, AttributeError) as diagnostic_error:
            details['diagnostic_error'] = f'{type(diagnostic_error).__name__}: {diagnostic_error}'[:500]
        cause = EvaluationFailure('missing_receipt', str(exc))
    elif isinstance(exc, ValueError) and not isinstance(exc, EvaluationFailure):
        # Matches a deterministic native ValueError traceback in the worker classifier.
        cause = EvaluationFailure('input_invalid', str(exc))
    else:
        cause = exc
    slot = SimpleNamespace(out_dir=child.parent, interruption_reason='',
                           proc=SimpleNamespace(returncode=getattr(exc, 'returncode', 1),
                                                _trex_worker_log_path=str(native_log)))
    return {'error_type': type(exc).__name__, 'message': str(exc)[:500],
            'failure_class': classify_evaluation_failure(slot, cause),
            'files': files, **details}


def checked_state_failures(value, frozen, directory):
    """Read only requested, hash-bound typed state failures."""
    from ..execution.tranches import TRANSIENT_FAILURES, TERMINAL_FAILURES, ADMINISTRATIVE_FAILURES
    if not isinstance(value, dict):
        raise ValueError('Target-panel state failures must be a mapping')
    known = {s['id'] for s in frozen['target_panel']['states']}
    if set(value) - known:
        raise ValueError('Unrequested target-panel failure')
    failures = {}
    for sid, failure in value.items():
        if (not isinstance(failure, dict)
                or failure.get('failure_class') not in TRANSIENT_FAILURES | TERMINAL_FAILURES | ADMINISTRATIVE_FAILURES
                or not isinstance(failure.get('message'), str)
                or not isinstance(failure.get('files'), dict) or not failure['files']):
            raise ValueError('Invalid target-panel failure evidence')
        for name, sha in failure['files'].items():
            if _sha(inside(directory, name)) != sha:
                raise ValueError('Target-panel failure artifact changed')
        failures[sid] = failure
    return failures


def failed_attempt_class(failures, fallback):
    """A required terminal state cannot be repaired by repeating the same panel."""
    from ..execution.tranches import ADMINISTRATIVE_FAILURES, TERMINAL_FAILURES
    if fallback in ADMINISTRATIVE_FAILURES:
        return fallback
    classes = [failure['failure_class'] for failure in failures.values()]
    return next((c for c in classes if c in TERMINAL_FAILURES), classes[0] if classes else fallback)


def run_panel(launch_path, launch, run_single):
    """Publish each completed state immediately; preserve partial panels if another state fails."""
    import subprocess
    root = Path(launch_path).parent
    receipt = {'launch_sha256': _sha(launch_path), 'samples': [], 'state_failures': {}}
    atomic_json(root / 'protenix_completed.json', receipt)
    for state, frozen in state_inputs(launch['frozen']):
        directory = root / state['id']
        directory.mkdir()
        child = directory / 'observation_launch.json'
        atomic_json(child, {**launch, 'frozen': frozen})
        try:
            run_single(child)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            receipt['state_failures'][state['id']] = _state_failure(child, exc, root)
        completed = directory / 'protenix_completed.json'
        if completed.exists():
            value = json.loads(completed.read_text())
            if value['launch_sha256'] != _sha(child):
                raise ValueError('Target state result belongs to another launch')
            for sample in value['samples']:
                prefix = state['id'] + '/'
                receipt['samples'].append({**sample, 'target_state': state['id'],
                    **{k: prefix + sample[k] for k in ('pdb', 'confidence', 'assessment')},
                    'files': {**{prefix + k: v for k, v in sample['files'].items()},
                              str(child.relative_to(root)): _sha(child)}})
        atomic_json(root / 'protenix_completed.json', receipt)


def diagnostics(directory, meta, state, contact_A):
    prediction = inside(directory, meta['pdb'])
    model = read_protein(prediction)
    chains = [c for c in model if residues(c)]
    expected = state['sequence_input']['chains']
    if [[c.id, sequence(c)] for c in chains] != expected:
        raise ValueError('Prediction chain identities differ from the frozen panel member')
    with np.load(inside(directory, meta['confidence']), allow_pickle=False) as arrays:
        plddt, pae = arrays['plddt_fraction'], arrays['pae']
    lengths = [len(s) for _, s in expected]
    n, first_binder = sum(lengths), sum(lengths[:-1])
    if (plddt.shape != (n,) or pae.shape != (n, n) or not np.isfinite(plddt).all()
            or not np.isfinite(pae).all() or ((plddt < 0) | (plddt > 1)).any() or (pae < 0).any()):
        raise ValueError('Invalid panel confidence arrays')
    assessment = json.loads(inside(directory, meta['assessment']).read_text())
    summary = assessment['native_summary']
    from .structure import residue_contacts, read_chains
    geometry = read_chains(prediction)
    binder = geometry[chains[-1].id]
    offset = 0
    per_chain = {}
    for chain, length in zip(chains[:-1], lengths[:-1]):
        contacts = residue_contacts(binder, geometry[chain.id], contact_A)
        vals = [float((pae[first_binder+i, offset+j]+pae[offset+j, first_binder+i])/2) for i,j in contacts]
        per_chain[chain.id] = {'contact_residue_pairs': len(contacts),
                              'contact_pae_A': statistics.mean(vals) if vals else None}
        offset += length
    out = {'mapping_status': 'complete', 'binder_plddt': float(plddt[first_binder:].mean()*100),
           'predicted_interface_by_chain': per_chain, 'native_ranking_score': summary['ranking_score'],
           'native_has_clash': summary['has_clash']}
    if type(out['native_has_clash']) is not bool or not np.isfinite(out['native_ranking_score']):
        raise ValueError('Invalid native panel confidence summary')
    for key, value in [('iptm','native_iptm_all_chains'),('ptm','native_ptm')]:
        number = summary[key]
        if type(number) not in (int,float) or not np.isfinite(number) or not 0 <= number <= 1:
            raise ValueError('Invalid native confidence fraction')
        out[value] = number
    for key, dest in [('chain_iptm','native_binder_iptm'),('chain_ptm','native_binder_ptm')]:
        if key in summary:
            arr = np.asarray(summary[key], dtype=float)
            if arr.shape != (len(chains),) or not np.isfinite(arr).all() or ((arr<0)|(arr>1)).any():
                raise ValueError('Invalid native binder confidence array')
            out[dest] = float(arr[-1])
    if 'chain_pair_iptm' in summary:
        arr = np.asarray(summary['chain_pair_iptm'], dtype=float)
        if arr.shape != (len(chains),len(chains)) or not np.isfinite(arr).all() or ((arr<0)|(arr>1)).any():
            raise ValueError('Invalid native chain-pair confidence')
        out['native_binder_target_pair_iptm'] = {c.id: {'binder_aligned':float(arr[-1,i]),
            'target_aligned':float(arr[i,-1]),'mean':float((arr[-1,i]+arr[i,-1])/2)} for i,c in enumerate(chains[:-1])}
    return out


def ingest(adapter, record, attempt, row):
    from .ingest import _base
    from . import protocols
    frozen = record['frozen_input']
    panel = frozen['target_panel']
    list(state_inputs(frozen))
    spec = protocols.spec(record['protocol_id'])
    directory = Path(row.artifacts['output_dir'])
    published = json.loads(row.artifacts['samples'])
    failures = {}
    if row.artifacts.get('native_receipt'):
        with storage_write('target panel native receipt read'):
            path = Path(row.artifacts['native_receipt'])
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row.artifacts['native_receipt_sha256']:
                raise ValueError('Target-panel native receipt changed')
            native = json.loads(raw)
            if native['samples'] != published:
                raise ValueError('Target-panel samples differ from their native receipt')
            failures = checked_state_failures(native.get('state_failures', {}), frozen, directory)
    by_key = {}
    for item in published:
        key = (item['target_state'],item['model'],item['seed'],item['native_sample_index'])
        if key in by_key:
            raise ValueError('Duplicate target-panel sample')
        by_key[key] = item
    samples, keys = [], []
    planned = list(product([s['id'] for s in panel['states']],frozen['sample_models'],
                           frozen['sample_seeds'],range(spec['samples_per_seed'])))
    if set(by_key)-set(planned):
        raise ValueError('Unrequested target-panel sample')
    for sid, model, seed, rank in planned:
        state = next(s for s in panel['states'] if s['id']==sid)
        meta = by_key.get((sid,model,seed,rank))
        sample = {'target_state':sid,'model':model,'seed':seed,'native_sample_index':rank,'label':None}
        if meta is None:
            failure = failures.get(sid)
            reason = (failure['message'] if failure else 'worker did not publish this planned sample')
            sample.update(mapping_status='missing_sample', reason=reason)
        else:
            try:
                with storage_write('target panel prediction read'):
                    for name, sha in meta['files'].items():
                        if _sha(inside(directory,name)) != sha:
                            raise ValueError('Target-panel prediction artifact changed')
                    sample.update(diagnostics(directory,meta,state,spec['contact_definition']['heavy_atom_contact_A']))
                sample['files'] = meta['files']
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                from ..identity import StorageWriteError
                if isinstance(exc, StorageWriteError):
                    raise
                sample.update(mapping_status='invalid',reason=f'{type(exc).__name__}: {exc}'[:300])
        samples.append(sample)
        keys.append(digest({'schema':'trex.target-panel-evaluation.v1','request':record['request_key'],
                            'molecule':record['molecule_key'],'target_state':state,'model':model,'seed':seed,'rank':rank}))
    comparisons = []
    metrics_names = ('binder_plddt','native_binder_iptm','native_binder_ptm')
    for model, seed in product(frozen['sample_models'],frozen['sample_seeds']):
        states = {}
        for state in panel['states']:
            rows = [s for s in samples if s['target_state']==state['id'] and s['model']==model and s['seed']==seed]
            valid = [s for s in rows if s['mapping_status']=='complete']
            stats = {}
            for name in metrics_names:
                values = [s[name] for s in valid if name in s]
                stats[name] = {'n':len(values),'median':statistics.median(values) if values else None,
                               'min':min(values) if values else None,'max':max(values) if values else None}
            states[state['id']] = {'complete_samples':len(valid),'planned_samples':len(rows),'metrics':stats}
        comparisons.append({'model':model,'seed':seed,'all_states_complete':all(
            s['complete_samples']==s['planned_samples'] for s in states.values()),'states':states})
    complete = sum(s['mapping_status']=='complete' for s in samples)
    missing = [s for s in samples if s['mapping_status']=='missing_sample']
    body = {**_base(record,attempt),'status':'incomplete' if missing or failures else 'complete',
        'state_failures':failures,
        'evaluation_keys':keys,'samples':samples,'target_panel':panel_view(panel),
        'comparison':comparisons,'interpretation':INTERPRETATION,
        'pose_support':'inconclusive_or_unavailable','pose_profile':None,'r_pose_policy_id':None,
        'aggregate':{'model':None,'raw_label':None,'samples_consistent':False,
            'complete_samples':complete,'planned_samples':len(planned),
            'inconclusive_reason':'raw_target_panel_diagnostics_no_binding_or_support_verdict'},
        'metric_definitions':{'binder_plddt':'Residue-mean binder pLDDT, 0-100.',
            'native_binder_iptm':'Official Protenix binder chain_iptm; chain composition affects this metric.',
            'native_binder_target_pair_iptm':'Native chain_pair_iptm, both directions and mean, by physical target chain.',
            'contact_pae_A':'Symmetric PAE mean over predicted binder-target residue contacts; null if no contacts.',
            'contact_residue_pairs':f'Heavy atom contacts within {spec["contact_definition"]["heavy_atom_contact_A"]} Angstrom; descriptive cutoff, no pass/fail.'}}
    if missing:
        body['incomplete_reason']='missing_samples: '+','.join(f'{s["target_state"]}:{s["model"]}:{s["seed"]}:{s["native_sample_index"]}' for s in missing)
    if failures:
        body['incomplete_reason'] = '; '.join(f"{sid}: {f['failure_class']}: {f['message']}"
                                             for sid, f in failures.items())
    body['invalid_samples']=[{k:s[k] for k in ('target_state','model','seed','native_sample_index','reason')} for s in samples if s['mapping_status']!='complete']
    return body,{'complete_samples':float(complete),'planned_samples':float(len(planned))}
