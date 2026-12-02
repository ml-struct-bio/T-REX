"""One authored target-MSA input; generated native bindings, never model changes.

Campaigns without target.msa keep the registry's runtime target inputs. Campaigns
with it derive sequence from structure and refuse conflicting queries before selection.
Receipt derivation records input/path rebinding; it is not fresh GPU evidence.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import math
from pathlib import Path

from ..af2_observation import file_sha256
from ..identity import atomic_json, digest


def parse_ph(value):
    """Authored assay endpoints; they select a token direction, not a predicted pH."""
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) != {'on_pH', 'off_pH'}:
        raise ValueError('target.ph requires on_pH and off_pH')
    if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 14
           for x in value.values()) or value['on_pH'] == value['off_pH']:
        raise ValueError('target.ph endpoints must be distinct finite values in [0,14]')
    return {key: float(value[key]) for key in ('on_pH', 'off_pH')}


def ph_assay_conditions(value):
    """Single endpoint authority shared by the solver and role context."""
    if not value:
        return {}
    values = parse_ph(value)
    if not values:
        return {}
    return {**values, 'desired_direction': 'low_pH_ON' if values['on_pH'] < values['off_pH'] else 'low_pH_OFF',
            'measurement_status': 'unmeasured'}


def bind_ph_context(context, value):
    """Keep the declared endpoints and pH diagnostics consistent in a fresh context."""
    endpoints = ph_assay_conditions(value)
    if endpoints:
        context.setdefault('objectives', {}).setdefault('assay_conditions', {})['ph'] = endpoints
        context.setdefault('diagnostics', {})['ph_values'] = sorted([endpoints['on_pH'], endpoints['off_pH']])
    return context


def parse_mouse(value, base):
    """Paths are relative to the same campaign entry as hotspots/structure/MSA."""
    if value is None:
        return {}
    required = {'pdb', 'correspondence', 'scope', 'chain_map', 'endpoint_pH'}
    optional = {'max_superposition_rmsd_A', 'species', 'reference_species'}
    if not isinstance(value, dict) or not required <= set(value) or set(value) - required - optional:
        raise ValueError(f'target.mouse requires {sorted(required)}; optional: {sorted(optional)}')
    out = copy.deepcopy(value)
    out.setdefault('max_superposition_rmsd_A', None)
    for key in ('species', 'reference_species'):
        if key in out and (not isinstance(out[key], str) or not out[key].strip()):
            raise ValueError(f'target.mouse.{key} must be a nonempty species label')
        # Keep the serialized shape unchanged unless labels were authored.
        if key in out:
            out[key] = out[key].strip()
    for key in ('pdb', 'correspondence'):
        if not isinstance(out[key], str) or not out[key].strip():
            raise ValueError(f'target.mouse.{key} must be an explicit input path')
        out[key] = str((Path(base) / Path(out[key]).expanduser()).resolve())
    return out


def parse_geometry(value, base):
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) != {'full_pdb', 'correspondence', 'unresolved_regions'}:
        raise ValueError('target.geometry requires full_pdb, correspondence and unresolved_regions')
    out = copy.deepcopy(value)
    for key in ('full_pdb', 'correspondence'):
        if not isinstance(out[key], str) or not out[key].strip():
            raise ValueError(f'target.geometry.{key} must be an explicit path')
        out[key] = str((Path(base) / Path(out[key]).expanduser()).resolve())
    if not isinstance(out['unresolved_regions'], list) or any(not isinstance(r, str) or not r.strip()
                                                           for r in out['unresolved_regions']):
        raise ValueError('target.geometry.unresolved_regions must explicitly list unmodelled regions')
    return out


def parse_msa(value, base):
    if value is None:
        return {}
    if not isinstance(value, dict) or not value:
        raise ValueError('target.msa must map target chain labels to unpaired/optional paired A3M paths')
    out = {}
    for chain, entry in value.items():
        if not isinstance(chain, str) or len(chain) != 1 or not isinstance(entry, dict):
            raise ValueError('target.msa requires one-character target chain labels and A3M mappings')
        if 'unpaired' not in entry or set(entry) - {'unpaired', 'paired', 'pxdesign_unpaired', 'pxdesign_msa_mode'}:
            raise ValueError('target.msa chain requires unpaired and optional paired/pxdesign_unpaired A3M paths')
        out[chain] = {}
        for key, path in entry.items():
            if key == 'pxdesign_msa_mode':
                if not isinstance(path, str) or not path:
                    raise ValueError('target.msa pxdesign_msa_mode must be an explicit mode string')
                out[chain][key] = path
                continue
            if not isinstance(path, str) or not path.strip():
                raise ValueError('target.msa A3M paths must be nonempty strings')
            expanded = Path(path).expanduser()
            out[chain][key] = (expanded if expanded.is_absolute() else Path(base) / expanded).resolve()
    return out


def a3m_rows(path):
    rows, current = [], None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('>'):
            if current is not None:
                rows.append(current)
            current = ''
        elif current is not None:
            current += line
        else:
            raise ValueError('target.msa requires A3M records with headers')
    if current is not None:
        rows.append(current)
    if not rows or not all(rows):
        raise ValueError('target.msa contains no complete alignment records')
    return rows


def resolved_msa(target, pdb, chains):
    if not target.msa:
        return {}
    from ..methods.contracts import target_identity
    identity = target_identity(pdb, chains)
    entries = identity.get('chains', [identity])
    sequences = {e['chain']: e['sequence'] for e in entries}
    if set(target.msa) - sequences.keys():
        raise ValueError('target.msa names a chain outside the prepared target')
    by_sequence = {}
    for chain, inputs in target.msa.items():
        sequence = sequences[chain]
        mode = inputs.get('pxdesign_msa_mode', 'searched')
        inputs = {key: path for key, path in inputs.items() if key != 'pxdesign_msa_mode'}
        rows = {key: a3m_rows(path) for key, path in inputs.items()}
        if any(''.join(c for c in row[0] if not c.islower() and c not in '-.') != sequence for row in rows.values()):
            raise ValueError(f'target.msa query differs from prepared chain {chain}')
        entry = {'sequence': sequence, 'files': dict(inputs), 'sha256': {k: file_sha256(p) for k, p in inputs.items()},
                 'rows': rows, 'authored_chain': chain, 'pxdesign_msa_mode': mode}
        if sequence in by_sequence and (by_sequence[sequence]['sha256'] != entry['sha256']
                or by_sequence[sequence]['pxdesign_msa_mode'] != mode):
            raise ValueError('Identical target sequences have conflicting authored MSAs')
        by_sequence[sequence] = entry
    if set(sequences.values()) - by_sequence.keys():
        raise ValueError('target.msa lacks an alignment for a distinct physical target sequence')
    return by_sequence


def _ref(path):
    return {'path': str(path), 'sha256': file_sha256(Path(path))}


def bind_registry(defn, registry, run, *, require_qualification=True):
    """Materialize target inputs and reviewed path bindings before qualification checks.

    Native GPU receipts stay separate. A changed target MSA changes the input
    asset identity while the exact model/environment/plugin evidence is retained.
    No qualification is created from an absent/failed original receipt.
    """
    msa = resolved_msa(defn.campaign.target, defn.target_pdb, defn.constraint.chain_ids)
    if not msa:
        if ('pxdesign' in defn.methods and 'pxdesign' in registry.get('methods', {})
                and 'methods_runtime' in registry):
            import json
            from ..methods.contracts import target_identity
            runtime = json.loads(Path(registry['methods_runtime']['path']).read_text())['methods']['pxdesign']
            identity = target_identity(defn.target_pdb, defn.constraint.chain_ids)
            from ..methods.catalog import import_plugin
            try:
                import_plugin('trex_pxdesign.msa').target_msas(runtime, identity)
            except ValueError as exc:
                raise ValueError('PXDesign runtime target differs from campaign target; configure target.msa') from exc
        return registry, {}, {}
    import json
    from ..methods.catalog import import_plugin
    from ..methods.contracts import sha256
    out = Path(run) / 'native_inputs/target_msa'
    out.mkdir(parents=True, exist_ok=False)
    generated, authored = {}, {}
    for sequence, item in msa.items():
        key = hashlib.sha256(sequence.encode()).hexdigest()
        directory = out / key
        directory.mkdir()
        unpaired, paired = directory / 'non_pairing.a3m', directory / 'pairing.a3m'
        unpaired.write_bytes(item['files']['unpaired'].read_bytes())
        paired.write_bytes(item['files']['paired'].read_bytes() if 'paired' in item['files']
                           else ('>query\n' + sequence + '\n').encode())
        if any(file_sha256(item['files'][k]) != value for k, value in item['sha256'].items()):
            raise ValueError('target.msa changed during preparation')
        csv_path = directory / 'boltz.csv'
        with csv_path.open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['key', 'sequence'])
            writer.writerows((-1, row) for row in item['rows']['unpaired'])
        px_directory = directory
        if 'pxdesign_unpaired' in item['files']:
            px_directory = directory / 'pxdesign'
            px_directory.mkdir()
            (px_directory / 'non_pairing.a3m').write_bytes(item['files']['pxdesign_unpaired'].read_bytes())
            (px_directory / 'pairing.a3m').write_bytes(paired.read_bytes())
        generated[key] = {'directory': str(px_directory), 'unpaired': str(unpaired), 'paired': str(paired),
                          'boltz_csv': str(csv_path)}
        authored[key] = {'chain': item['authored_chain'], 'sequence_sha256': key,
                         'inputs': {k: _ref(p) for k, p in item['files'].items()},
                         'unpaired_rows': len(item['rows']['unpaired']),
                         'pxdesign_unpaired_rows': len(item['rows'].get('pxdesign_unpaired', item['rows']['unpaired'])),
                         'paired_rows': len(item['rows'].get('paired', [sequence])),
                         'pxdesign_msa_mode': item['pxdesign_msa_mode']}
    registry = copy.deepcopy(registry)
    if 'pxdesign' in defn.methods:
        if 'methods_runtime' not in registry:
            raise ValueError('PXDesign target binding requires the operator model/runtime registry')
        runtime_doc = json.loads(Path(registry['methods_runtime']['path']).read_text())
        runtime = runtime_doc['methods']['pxdesign']
        module = import_plugin('trex_pxdesign.adapter')
        definition = module.definition()
        old_roots = {Path(item['msa_dir']).resolve() for item in module.msa_records(runtime).values()}
        revision = definition.spec['source_revision']
        if require_qualification:
            old_q_ref = _ref(Path(runtime['gpu_qualification']))
            old_q = json.loads(Path(old_q_ref['path']).read_text())
            old_digest = digest({'revision': revision, 'assets': runtime['assets'],
                                 'models': runtime.get('models', {}), 'protocol': definition.protocol(runtime)})
            if old_q.get('status') != 'passed' or old_q.get('family') != 'pxdesign' or old_q.get('asset_digest') != old_digest:
                raise ValueError('PXDesign source runtime does not match its original native GPU evidence')
        for item in authored.values():
            if item['pxdesign_msa_mode'] == 'searched' and item['pxdesign_unpaired_rows'] <= 1:
                raise ValueError('PXDesign searched mode needs a homology-searched non-pairing target MSA; '
                                 'declare pxdesign_msa_mode=query_only_fallback explicitly for query-only inputs')
        runtime['target_msas'] = {
            hashlib.sha256(sequence.encode()).hexdigest(): {
                'sequence': sequence,
                'msa_dir': str(Path(generated[hashlib.sha256(sequence.encode()).hexdigest()]['directory']).resolve()),
                'msa_mode': item['pxdesign_msa_mode']}
            for sequence, item in msa.items()}
        for key in ('msa_dir', 'target_sequence', 'msa_mode'):
            runtime.pop(key, None)
        module.msa_provenance(runtime)
        runtime.pop('msa_provenance_receipt', None)
        runtime['assets'] = {p: value for p, value in runtime['assets'].items()
                             if not any(Path(p).resolve().is_relative_to(root) for root in old_roots)}
        runtime['assets'].update({str(p.resolve()): sha256(p) for item in generated.values()
                                 for p in Path(item['directory']).iterdir() if p.is_file()})
        new_digest = digest({'revision': revision, 'assets': runtime['assets'],
                             'models': runtime.get('models', {}), 'protocol': definition.protocol(runtime)})
        if require_qualification:
            qualification = out / 'pxdesign_input_binding.json'
            atomic_json(qualification, {**old_q, 'asset_digest': new_digest, 'previous_qualification': old_q_ref,
                'qualification_kind': 'native_evidence_reused_with_checked_target_inputs',
                'target_input_binding': {'structure': _ref(defn.target_pdb), 'msa': authored,
                    'scope': 'Input/path rebinding only; not new GPU execution or a biological/target yield claim'}})
            runtime['gpu_qualification'] = str(qualification)
        else:
            runtime.pop('gpu_qualification', None)
        path = out / 'methods_runtime.json'
        atomic_json(path, runtime_doc)
        registry['methods_runtime'] = _ref(path)
    # Observation predictors get their MSA from the same generated target inputs.
    for pid, ref in registry.get('observations', {}).items():
        if pid not in defn.template['observations']:
            continue
        from ..observations import protocols
        family = protocols.spec(pid)['execution_family']
        if family not in {'observation_protenix', 'observation_boltz2'}:
            continue
        if 'execution_contract' in ref:
            original_ref = None
            receipt = ref['execution_contract']
        else:
            original_ref = {'path': ref['path'], 'sha256': ref['sha256']}
            if file_sha256(Path(ref['path'])) != ref['sha256']:
                raise ValueError(f'{pid}: input changed during target binding')
            receipt = json.loads(Path(ref['path']).read_text())
        runtime = receipt.get('predictor_runtime')
        if not isinstance(runtime, dict):
            raise ValueError(f'{pid}: qualified predictor runtime is missing')
        if family == 'observation_protenix':
            previous = set(runtime['target_msas'].values())
            counter_msas = {}
            if protocols.spec(pid).get('target_input') == 'protocol.target_panel':
                from ..observations.target_panel import validate_panel
                panel = validate_panel(defn.template['observations'][pid]['config']['target_panel'])
                for state in panel['states']:
                    for _, sequence in state['chains']:
                        key = hashlib.sha256(sequence.encode()).hexdigest()
                        if key in generated or key in counter_msas:
                            continue
                        path = Path(runtime['target_msas'][key])
                        if file_sha256(path) != runtime['files'].get(str(path)):
                            raise ValueError('Target-panel counter-target MSA changed')
                        if a3m_rows(path)[0] != sequence:
                            raise ValueError('Target-panel counter-target MSA query differs')
                        copied = out / ('panel_' + key + '.a3m')
                        copied.write_bytes(path.read_bytes())
                        if file_sha256(copied) != runtime['files'][str(path)]:
                            raise ValueError('Target-panel MSA changed during preparation')
                        counter_msas[key] = str(copied)
            runtime['target_msas'] = {**counter_msas, **{key: value['unpaired'] for key, value in generated.items()}}
            runtime['files'] = {p: value for p, value in runtime['files'].items() if p not in previous}
            runtime['files'].update({p: file_sha256(Path(p)) for p in runtime['target_msas'].values()})
        else:
            if len(generated) != 1:
                raise ValueError('Boltz shared-MSA adapter does not support heterogeneous target sequences')
            previous = runtime['target_msa']
            runtime['target_msa'] = next(iter(generated.values()))['boltz_csv']
            runtime['target_msa_sha256'] = file_sha256(Path(runtime['target_msa']))
            runtime['files'].pop(previous, None)
            runtime['files'][runtime['target_msa']] = runtime['target_msa_sha256']
        if require_qualification:
            receipt.update(previous_qualification=original_ref, target_input_binding=authored)
        else:
            receipt = {k: receipt[k] for k in ("runtime_identity", "predictor_runtime") if k in receipt}
        path = out / (pid + '_input_binding.json')
        atomic_json(path, receipt)
        if require_qualification:
            ref.update(_ref(path))
        else:
            config = ref.get("config", {})
            ref.clear()
            ref.update(execution_contract=receipt, config=config)
    report = out / 'binding.json'
    atomic_json(report, {'schema': 'trex.prepared-target-msa.v1', 'authored': authored, 'generated': generated,
                        'scope': 'Target input translation only; native models/scientific policy unchanged'})
    files = {'target_msa:' + str(p.relative_to(run)): _ref(p) for p in out.rglob('*') if p.is_file()}
    return registry, files, generated


def bind_observation_qualifications(defn, registry, run, *, target_profile, evaluator):
    """Reuse common software proof with checked inputs, not past measurements.

    Exact protocol verification stays unchanged. A private receipt records the
    tested target and current input binding; its original receipt is itself
    hash-bound. Qualifications outside the structural campaign profile, and those
    already matching, are untouched.
    """
    from types import SimpleNamespace
    import json
    import re
    import tempfile
    from ..campaign_profiles import STRUCTURAL_GOAL_PROFILE, STRUCTURAL_BINDER_PROFILE, STRUCTURAL_PROFILES
    from ..methods.contracts import target_identity
    from ..methods.catalog import import_plugin
    from ..observations import protocols, requests

    execution = defn.campaign.execution
    if (execution.campaign_goal_profile != STRUCTURAL_GOAL_PROFILE
            or execution.canonical_observation_profile not in STRUCTURAL_PROFILES
            or 'resolved_parts' not in defn.template):
        return registry, {}
    common = {'esmfold2_complex_prediction', 'boltz2_complex_prediction', 'protenix_complex_prediction',
              'mouse_af2_refold'}
    target_sha = digest(target_profile)
    bound = copy.deepcopy(registry)
    files = {}
    for pid, ref in list(bound.get('observations', {}).items()):
        if pid not in common or pid not in defn.template['observations']:
            continue
        original = {'path': ref['path'], 'sha256': ref['sha256']}
        if file_sha256(Path(original['path'])) != original['sha256']:
            raise ValueError(f'{pid}: original observation qualification changed')
        receipt = json.loads(Path(original['path']).read_text())
        tested_sha = receipt.get('target_profile_sha256')
        if tested_sha == target_sha:
            continue
        # As on the same-target path, a receipt that does not rebind makes this
        # observation unavailable with the reason (select_observations reports it); prepare continues.
        try:
            spec = protocols.spec(pid)
            config = {**defn.template['observations'][pid].get('config', {}), **ref.get('config', {})}
            if (receipt.get('status') != 'qualified'
                    or not isinstance(tested_sha, str) or not re.fullmatch('[0-9a-f]{64}', tested_sha)
                    or spec.get('campaign_observation_profile') != STRUCTURAL_BINDER_PROFILE
                    or spec.get('chain_policy') != 'prepared_chain_identity_v1'
                    or spec.get('package') or config.get('r_pose_policy')):
                raise ValueError(f'{pid}: only qualified common observations without target-specific support can rebind')
            if receipt.get('source_closure') is not None:
                from ..qualification.scopes import observation_scope
                covered = set(observation_scope(protocols.REPOSITORY_ROOT, pid)[0]) <= set(
                    receipt['source_closure'].get('roots') or ())
            else:
                covered = set(protocols.DEFAULT_SOURCES[pid]) <= set(receipt.get('source_files') or {})
            if not covered:
                raise ValueError(f'{pid}: original qualification lacks required observation source coverage')
            binding = {'schema': 'trex.observation-qualification-input-binding.v1',
                       'policy': 'validated_input_v1', 'original_qualification': original,
                       'tested_target_profile_sha256': tested_sha, 'run_target_profile_sha256': target_sha,
                       'structure': _ref(defn.target_pdb), 'constraint': _ref(defn.constraint_path),
                       'residue_map': _ref(defn.residue_map), 'context': _ref(defn.context_path),
                       'scientific_results_imported': False,
                       'scope': 'Common software qualification with checked current target inputs; not new native execution or biological validation.'}
            derived = {**receipt, 'target_profile_sha256': target_sha,
                       'qualification_input_binding': binding,
                       'runtime_files': {**receipt.get('runtime_files', {}), original['path']: original['sha256']}}
            adapter = SimpleNamespace(target_profile=target_profile, evaluator=evaluator,
                                      observation_profile=execution.canonical_observation_profile)
            # The derived receipt is verified from a staging copy and written under the run
            # only after every check below passed.
            with tempfile.TemporaryDirectory() as staging:
                staged = Path(staging) / (pid + '.json')
                atomic_json(staged, derived)
                # All existing identity/source/runtime/status checks still apply.
                protocols.verify_qualification(adapter, pid,
                    {'qualification_receipt': str(staged), 'qualification_sha256': file_sha256(staged)})
            if spec.get('target_input') == 'campaign.target.mouse':
                # The common AF2 executor is unchanged; bind this target's explicit
                # ortholog structure/map instead of transferring the tested target's biology.
                protocols.package_files(pid, config)
                binding['mouse_target'] = config['target_binding']
            else:
                identity = target_identity(defn.target_pdb, defn.constraint.chain_ids)
                entries = identity.get('chains', [identity])
                # The R input construction of admission and the qualification smoke (positional labels).
                # Existing validators inspect target entries; the final empty slot is
                # explicitly not a designed binder or a prediction input.
                from ..observations.identity import r_sequence_input
                sequence_spec, _ = r_sequence_input([entry['chain'] for entry in entries],
                                                    [entry['sequence'] for entry in entries], '')
                _, models = requests._r_sample_plan(spec, config)
                if spec['execution_family'] == 'observation_boltz2':
                    from ..observations.boltz2 import validate_runtime
                    validate_runtime(derived.get('predictor_runtime'), sequence_spec)
                elif spec['execution_family'] == 'observation_protenix':
                    from ..observations.protenix import validate_runtime
                    validate_runtime(derived.get('predictor_runtime'), sequence_spec, models, protocol_id=pid)
                else:
                    native = import_plugin('trex_esmfold2_r.native')
                    # Prove the native input plan retains every target chain. The empty
                    # binder slot is used only for this CPU input-contract check.
                    native.chain_plan({'target': identity, 'parent': {'binder_sequence': ''},
                                       'protocol': {'observation': {'sequence_input': sequence_spec}}})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            del bound['observations'][pid]
            bound.setdefault('observation_rebind_failures', {})[pid] = (
                f'receipt does not rebind to this target: {exc}')
            continue
        directory = Path(run) / 'native_inputs/observation_qualifications'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (pid + '.json')
        atomic_json(path, derived)  # the verified content (atomic_json is deterministic)
        ref.update(_ref(path))
        files['observation_qualification:' + pid] = _ref(path)
    return bound, files
