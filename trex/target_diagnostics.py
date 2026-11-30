"""Sequence-bound structural diagnostics; no new SU or experimental endpoints.

Cheap geometry runs during result ingestion. Optional PROPKA runs in a separate
CPU command, and selected result/parent observations freeze verified sidecars.
"""
from __future__ import annotations
import argparse
import collections
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import time

from .target_context import active_context, declared_chains, load_context, reference_positions
from .methods.contracts import complex_identity, digest, read_protein, residues, sha256, write_json

PROTOCOL = {'schema': 'trex.target-diagnostics.v1', 'heavy_atom_contact_cutoffs_A': [4., 5., 6.],
            'histidine_acid_cutoff_A': 4., 'clash_cutoff_A': 2.,
            'alignment': 'global; match2 mismatch-2 open-8 extend-0.5; first_optimum',
            'allocation_credit': 0., 'experimental_endpoint_credit': 0.,
            # Binder-side titratable interface measurement (same pose, no extra GPU cost).
            'binder_titratable_residues': ['H', 'D', 'E', 'K', 'R'],
            'binder_interface_cutoff_A': 5., 'binder_his_partner_cutoff_A': 4.,
            'binder_sidechain_burial_rel_sasa_max': 0.2,
            'sasa_algorithm': 'Bio.PDB.SASA.ShrakeRupley probe 1.4 A, 100 points',
            'sasa_max_sidechain_A2_source': 'Tien 2013 theoretical, side-chain component'}

#: Theoretical maximum side-chain solvent-accessible area (A^2), Tien et al. 2013 (theoretical
#: Gly-X-Gly), whole-residue value minus the 46 A^2 backbone component of glycine. Used only to
#: normalise a side-chain SASA into a relative burial; never a threshold on any scored axis.
MAX_SIDECHAIN_ASA = {'A': 75., 'R': 219., 'N': 119., 'D': 116., 'C': 109., 'Q': 148., 'E': 143.,
                     'G': 1., 'H': 148., 'I': 149., 'L': 155., 'K': 184., 'M': 177., 'F': 175.,
                     'P': 113., 'S': 90., 'T': 116., 'W': 212., 'Y': 187., 'V': 126.}
_BACKBONE = frozenset({'N', 'CA', 'C', 'O', 'OXT'})


def _atoms(chain):
    import numpy as np
    rows = residues(chain)
    atoms = [(i, aa, atom) for i, (residue, aa) in enumerate(rows)
             for atom in residue.get_atoms() if atom.element not in {'H', 'D'}]
    return rows, atoms, np.asarray([a.coord for _, _, a in atoms], dtype=float)


def _target_sequence(target):
    """Every physical target chain the context declares, as ``complex_identity`` expects.

    A homo-oligomer context states one protomer ``sequence`` plus ``copies`` (or
    ``chain_sequences``); the structure holds all of them plus the binder, so the identity
    check needs every chain (``A|B|C`` for a trimer), never the one protomer.
    """
    declared = declared_chains(target)
    return target['sequence'] if declared is None else '|'.join(seq for _, seq in declared)


def _sidechain_area(residue):
    """Side-chain heavy-atom SASA (A^2) of one residue, after ShrakeRupley has run."""
    return sum(float(getattr(atom, 'sasa', 0.) or 0.) for atom in residue.get_atoms()
               if atom.element not in {'H', 'D'} and atom.name not in _BACKBONE)


def _binder_titratable(model, identity, ta, tx, br, ba, bx, pairs, label, metrics, detail):
    """Binder-side titratable interface residues on the SAME pose (no new model, no GPU).

    A buried binder histidine at the interface is the direct pH-switch HYPOTHESIS for
    "binds at 7.4, not at 6.0": at pH 6.0 it gains charge. This measures the geometry and
    burial only -- it is never a measurement of pH-dependent binding, and never an axis,
    credit, selection or export input.
    """
    import numpy as np
    interface, partner_cut = PROTOCOL['binder_interface_cutoff_A'], PROTOCOL['binder_his_partner_cutoff_A']
    in_5A = {ba[int(j)][0] for j in pairs.col[pairs.data <= interface]}
    in_4A = {ba[int(j)][0] for j in pairs.col[pairs.data <= partner_cut]}
    counts = collections.Counter(br[i][1] for i in sorted(in_5A))
    detail['binder_interface_titratable_counts'] = {
        aa: int(counts.get(aa, 0)) for aa in PROTOCOL['binder_titratable_residues']}
    metrics['binder_interface_residue_count_5A'] = len(in_5A)
    for aa, key in (('H', 'his'), ('D', 'asp'), ('E', 'glu'), ('K', 'lys'), ('R', 'arg')):
        metrics[f'binder_interface_{key}_count'] = int(counts.get(aa, 0))
    his = [i for i, (_residue, aa) in enumerate(br) if aa == 'H']
    metrics['binder_his_total_count'] = len(his)
    metrics['binder_interface_his_count'] = int(counts.get('H', 0))
    detail['binder_titratable_interface_residues'] = rows = []
    detail['binder_histidine_sidechains_missing'] = missing = []
    if not his:
        metrics['binder_buried_interface_his_count'] = 0
        metrics['binder_interface_his_burial_unknown_count'] = 0
        metrics['binder_his_target_acid_pairs_4A'] = 0
        return
    # Side-chain burial only matters for a histidine whose imidazole is actually modelled, so the
    # two SASA passes run only then (a backbone-only pose costs nothing and reports unknown).
    complexed = free = []
    if any(all(a in br[i][0] for a in ('ND1', 'NE2')) for i in his):
        from Bio.PDB.SASA import ShrakeRupley
        ShrakeRupley().compute(model, level='A')
        complexed = [_sidechain_area(residue) for residue, _aa in br]
        detached = model[identity['binder_chain']].copy()
        ShrakeRupley().compute(detached, level='A')
        free = [_sidechain_area(residue) for residue, _aa in residues(detached)]
    acidic = {'D': ('OD1', 'OD2'), 'E': ('OE1', 'OE2')}
    partner_atoms = [(ta[k][0], ta[k][1], ta[k][2]) for k in range(len(ta))
                     if (ta[k][1] in acidic and ta[k][2].name in acidic[ta[k][1]])
                     or (ta[k][1] == 'H' and ta[k][2].name in ('ND1', 'NE2'))]
    buried = acid_pairs = unknown = 0
    for i in his:
        residue = br[i][0]
        heavy = np.asarray([a.coord for a in residue.get_atoms() if a.element not in {'H', 'D'}], dtype=float)
        distance = float(np.linalg.norm(heavy[:, None, :] - tx[None, :, :], axis=2).min()) if len(heavy) and len(tx) else None
        imidazole = [a for a in ('ND1', 'NE2') if a in residue]
        if len(imidazole) < 2:
            missing.append(i + 1)
        hx = np.asarray([residue[a].coord for a in imidazole], dtype=float) if imidazole else None
        partners = []
        if hx is not None:
            for key, aa, atom in partner_atoms:
                d = float(np.linalg.norm(hx - atom.coord, axis=1).min())
                if d <= partner_cut:
                    partners.append({'target_position': label(key), 'target_residue': aa, 'distance_A': d})
        partners.sort(key=lambda p: p['distance_A'])
        seen, unique = set(), []
        for p in partners:
            if p['target_position'] not in seen:
                seen.add(p['target_position'])
                unique.append(p)
        # A side chain that is not actually present has no burial: report unknown, never 0 A^2.
        incomplete = len(imidazole) < 2
        rel_complex = None if incomplete else _relative(complexed, i, 'H')
        rel_free = None if incomplete else _relative(free, i, 'H')
        is_buried = (None if rel_complex is None
                     else rel_complex <= PROTOCOL['binder_sidechain_burial_rel_sasa_max'])
        at_interface = i in in_5A
        unknown += int(at_interface and is_buried is None)
        buried += int(at_interface and bool(is_buried))
        acid_pairs += sum(1 for p in unique if p['target_residue'] in acidic)
        rows.append({'binder_residue': i + 1, 'residue': 'H',
                     'min_target_distance_A': distance,
                     'in_contact_set_4A': i in in_4A, 'in_contact_set_5A': at_interface,
                     'sidechain_rel_sasa_complex': rel_complex, 'sidechain_rel_sasa_free_binder': rel_free,
                     'sidechain_rel_sasa_delta': (None if rel_complex is None or rel_free is None
                                                  else rel_free - rel_complex),
                     'buried_in_complex': is_buried,
                     'sidechain_atoms_missing': incomplete,
                     'target_partners_4A': unique[:6]})
    rows.sort(key=lambda r: (r['min_target_distance_A'] is None, r['min_target_distance_A']))
    detail['binder_titratable_interface_residues'] = rows[:8]
    metrics['binder_buried_interface_his_count'] = buried
    metrics['binder_interface_his_burial_unknown_count'] = unknown
    metrics['binder_his_target_acid_pairs_4A'] = acid_pairs
    near = [r['min_target_distance_A'] for r in rows if r['min_target_distance_A'] is not None]
    if near:
        metrics['binder_his_min_target_distance_A'] = min(near)


def _relative(values, index, aa):
    if not (0 <= index < len(values)):
        return None
    return values[index] / MAX_SIDECHAIN_ASA[aa]


def geometry(path, context):
    """Contact/His/mouse diagnostics. Multichain contexts are read over every target chain;
    per-residue sets are keyed (chain, protomer position) and the His metrics take the
    C3-invariant aggregate over copies (chain labels are observation identifiers only)."""
    import numpy as np
    from Bio import Align
    target = context['target']
    declared = declared_chains(target)
    multichain = declared is not None
    identity = complex_identity(path, _target_sequence(target))
    model = read_protein(path)
    chains = identity['target_chain'].split(',')
    tr, ta, coords, positions = [], [], [], {}
    for k, name in enumerate(chains):  # complex_identity lists them in the declared order
        rows, atoms, xyz = _atoms(model[name])
        positions[name] = reference_positions(target, declared[k][0] if multichain else None, len(rows))
        tr.extend(rows)
        ta.extend(((name, i) if multichain else i, aa, atom) for i, aa, atom in atoms)
        coords.append(xyz)
    tx = np.concatenate(coords) if coords else np.zeros((0, 3))
    br, ba, bx = _atoms(model[identity['binder_chain']])
    if not len(tx) or not len(bx) or not np.isfinite(tx).all() or not np.isfinite(bx).all():
        raise ValueError('Empty/nonfinite heavy-atom coordinates')
    from types import SimpleNamespace
    rr, cc, dd = [], [], []
    for start in range(0, len(tx), 64):
        distance2 = np.sum((tx[start:start+64, None, :] - bx[None, :, :])**2, axis=2)
        row, column = np.nonzero(distance2 <= 36.)
        rr.append(row+start); cc.append(column); dd.append(np.sqrt(distance2[row,column]))
    pairs = SimpleNamespace(row=np.concatenate(rr), col=np.concatenate(cc), data=np.concatenate(dd))
    expected = dict(zip('ACDEFGHIKLMNPQRSTVWY', [5,6,8,9,11,4,10,8,9,8,8,8,7,9,11,6,7,7,14,12]))
    missing_atoms = sum(max(0, expected[aa] - len([a for a in residue.get_atoms() if a.element not in {'H','D'} and a.name != 'OXT'])) for residue,aa in tr+br)
    metrics, detail = {'missing_expected_heavy_atoms': missing_atoms}, {}
    for cutoff in (4, 5, 6):
        mask = pairs.data <= cutoff
        metrics[f'heavy_atom_pairs_{cutoff}A'] = int(mask.sum())
    metrics['interchain_clash_pairs_below_2A'] = int((pairs.data < 2.).sum())
    contact_atoms = pairs.row[pairs.data <= 5.]
    contacts = sorted({ta[int(i)][0] for i in contact_atoms})
    weights = collections.Counter(ta[int(i)][0] for i in contact_atoms)
    # The declared reference positions, not residue_start + index (a gap).
    label = lambda key: (f'{key[0]}:{positions[key[0]][key[1]]}' if multichain else positions[chains[0]][key])
    detail['target_contact_reference_positions_5A'] = [label(k) for k in contacts]
    diagnostics = context.get('diagnostics', {})
    from .campaign_objective import diagnostic_groups
    groups = diagnostic_groups(context)
    ph_enabled = 'ph_geometry' in groups
    mouse_enabled = 'mouse_conservation' in groups
    histidines = diagnostics.get('histidine_positions', []) if ph_enabled else []
    support, missing = [], []
    acid = [(j, atom) for j, aa, atom in ba if aa in 'DE' and atom.name in {'OD1','OD2','OE1','OE2'}]
    by_chain = {name: residues(model[name]) for name in chains}
    for pos in histidines:
        distances, partners = [], set()
        for name in chains:
            residue = by_chain[name][positions[name].index(pos)][0] if pos in positions[name] else {}
            if not all(atom in residue for atom in ('ND1', 'NE2')):
                missing.append(f'{name}:{pos}' if multichain else pos)
                continue
            hx = np.asarray([residue[atom].coord for atom in ('ND1','NE2')])
            distances.append(float(np.linalg.norm(hx[:,None,:]-bx[None,:,:],axis=2).min()))
            for binder_index, atom in acid:
                distance = float(np.linalg.norm(hx-atom.coord, axis=1).min())
                if distance <= 4.:
                    entry = {'target_histidine': pos, 'binder_residue': binder_index+1, 'distance_A': distance}
                    if multichain:
                        entry['target_chain'] = name
                    support.append(entry)
                    partners.add(binder_index+1)
        if distances:
            metrics[f'h{pos}_min_binder_distance_A'] = min(distances)
            metrics[f'h{pos}_acid_partner_count_4A'] = len(partners)
    if ph_enabled:
        detail['histidine_acid_contacts'] = support
        detail['histidine_sidechains_missing'] = missing
        _binder_titratable(model, identity, ta, tx, br, ba, bx, pairs, label, metrics, detail)
    mouse_by_chain = diagnostics.get('mouse_by_chain')
    if mouse_enabled and (mouse_by_chain or diagnostics.get('mouse_sequence')):
        if mouse_by_chain or diagnostics.get('mouse_residue_mapping') is not None:
            detail['mouse_correspondence'] = {'basis': 'explicit_target_residue_pairs_v1',
                                             'sha256': diagnostics.get('mouse_mapping_sha256')}
        human_residues, mouse_residues = {}, {}
        for n, name in enumerate(chains):
            campaign_chain, human = declared[n] if multichain else (None, target['sequence'])
            # Native chain labels may differ; complex_identity returns declared sequence order.
            if mouse_by_chain:
                entry = mouse_by_chain[campaign_chain]
                # Identical human copies are indistinguishable by sequence. A
                # native chain permutation is harmless only if their maps agree.
                if any(mouse_by_chain[c] != entry for c, seq in declared if seq == human):
                    entry = {}
                    detail['mouse_correspondence'].setdefault('unresolved_target_chains', []).append(name)
            else:
                entry = diagnostics if human == target['sequence'] else {}
            mouse = entry.get('mouse_sequence')
            mapping = {}
            if mouse:
                explicit = entry.get('mouse_residue_mapping')
                if explicit is not None:
                    mapping = {int(i): j for i, j in explicit.items()}
                else:
                    aligner = Align.PairwiseAligner(mode='global', match_score=2, mismatch_score=-2,
                                                   open_gap_score=-8, extend_gap_score=-.5)
                    alignment = aligner.align(human, mouse)[0]
                    mapping = {int(i): int(j) for (a,b),(c,d) in zip(*alignment.aligned)
                               for i,j in zip(range(a,b), range(c,d))}
            for i, aa in enumerate(human):
                key = (name, i) if multichain else i
                human_residues[key] = aa
                if i in mapping:
                    mouse_residues[key] = mouse[mapping[i]]
        covered = [k for k in contacts if k in mouse_residues]
        same = {k for k in covered if human_residues[k] == mouse_residues[k]}
        if contacts:
            metrics['human_mouse_interface_alignment_coverage'] = len(covered)/len(contacts)
            metrics['human_mouse_interface_identity'] = len(same)/len(contacts)
            metrics['human_mouse_contact_pair_weighted_identity'] = sum(weights[k] for k in same)/sum(weights.values())
        detail['interface_substitutions_or_gaps'] = [
            {'human_position': label(k), 'human': human_residues[k],
             'mouse': mouse_residues.get(k)} for k in contacts if k not in same]
    # Only the target's own declared assay pH pair; no other target's values.
    ph = diagnostics.get('ph_values')
    assumptions = diagnostics.get('histidine_pka_assumptions', [6., 6.5, 7.])
    detail['histidine_protonation_assumptions'] = [
        {'assumed_pka': pka, 'ph_low': ph[0], 'ph_high': ph[1],
         'fraction_low': 1/(1+10**(ph[0]-pka)), 'fraction_high': 1/(1+10**(ph[1]-pka))}
        for pka in assumptions] if ph_enabled and ph else []
    if not ph_enabled:
        detail.pop('histidine_protonation_assumptions', None)
    return identity, metrics, detail


def _path(record, context_sha, directory):
    # Link to a concrete result; repeated poses across methods keep their provenance.
    return Path(directory) / (digest({'result_id': record.result_id, 'context': context_sha, 'implementation': sha256(Path(__file__))}) + '.json')


def assess_record(record, context, context_sha, directory):
    path = _path(record, context_sha, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return path
        start = time.monotonic()
        protocol = PROTOCOL
        if {'mouse_residue_mapping', 'mouse_by_chain'} & context.get('diagnostics', {}).keys():
            protocol = {**PROTOCOL, 'alignment': 'explicit_target_residue_pairs_v1'}
        report = {'schema': PROTOCOL['schema'], 'parent_result_id': record.result_id,
                  'target_id': record.target_id, 'target_context_sha256': context_sha,
                  'target_sequence_sha256': context['target']['sequence_sha256'],
                  'pose_source': record.method_family,
                  'protocol': protocol, 'protocol_sha256': digest({'protocol':protocol,'implementation':sha256(Path(__file__))}),
                  'implementation_sha256':sha256(Path(__file__)),
                  'endpoints': {'pH_selectivity': 'not_measured', 'mouse_cross_reactivity': 'not_evaluated', 'affinity': 'not_measured'},
                  'propka_status': 'not_run', 'metrics': {},
                  'limitations': ['Contact geometry does not measure affinity or pH selectivity.',
                                  'Sequence conservation does not establish mouse binding.',
                                  'Assumed histidine pKa is not a predicted binding pKa shift.',
                                  'Binder histidine burial is a geometric hypothesis, not a measured or '
                                  'predicted pH-dependent binding difference.',
                                  'No glycan, conformational-ensemble or ionic-strength model.']}
        from .campaign_objective import secondary_goals, diagnostic_groups
        goals = secondary_goals(context)
        groups = diagnostic_groups(context)
        if goals is not None:
            report['endpoints'] = {goal['id']: 'not_assessed' for goal in goals}
            report['limitations'] = ['Structural geometry is not an experimental endpoint measurement.',
                                    'No glycan, conformational-ensemble or ionic-strength model.']
        report['enabled_diagnostic_groups'] = sorted(groups)
        if 'ph_geometry' not in groups:
            report.pop('propka_status', None)
        try:
            structure = Path(record.artifacts['pdb_path'])
            report['input_structure_sha256'] = sha256(structure)
            identity, metrics, detail = geometry(structure, context)
            report.update(status='computed', metrics=metrics, detail=detail,
                          binder_sequence_sha256=hashlib.sha256(identity['binder_sequence'].encode()).hexdigest())
            if sha256(structure) != report['input_structure_sha256']:
                raise ValueError('Structure changed during assessment')
        except Exception as exc:
            report.update(status='failed', metrics={}, failure={'exception':type(exc).__name__, 'message':str(exc)[:500]})
        report['cpu_wall_s'] = time.monotonic()-start
        write_json(path, report)
    return path


def annotate_record(record, directory):
    context = active_context(record.target_id)
    from .campaign_objective import diagnostic_groups
    if context is None or not diagnostic_groups(context[0]) or record.exit_status != 'ok' or not record.artifacts.get('pdb_path'):
        return record
    path = assess_record(record, *context, directory)
    return replace(record, artifacts={**record.artifacts, 'target_diagnostics': str(path),
                                     'target_diagnostics_sha256':sha256(path)})


def read_report(record, directory=None, *, include_propka=True):
    """Verify and parse one report byte sequence; overlays are optional for exact base lookup."""
    path = record.artifacts.get('target_diagnostics')
    if not path and directory:
        context = active_context(record.target_id)
        if context:
            path = _path(record, context[1], directory)
    if not path or not Path(path).is_file():
        return None
    expected = record.artifacts.get('target_diagnostics_sha256')
    raw = Path(path).read_bytes()
    artifact_sha = hashlib.sha256(raw).hexdigest()
    if expected and artifact_sha != expected:
        raise ValueError('Target diagnostics artifact changed')
    report = json.loads(raw)
    if report['parent_result_id'] != record.result_id or report['target_id'] != record.target_id:
        raise ValueError('Target diagnostics parent identity mismatch')
    if report.get('input_structure_sha256') != sha256(record.artifacts['pdb_path']):
        raise ValueError('Target diagnostics refer to a different structure')
    context = active_context(record.target_id)
    if context is not None and report['target_context_sha256'] != context[1]:
        raise ValueError('Target diagnostics refer to a different task context')
    pka_path = Path(path).with_suffix('.propka.json')
    if include_propka and pka_path.is_file():
        pka_raw = pka_path.read_bytes()
        pka = json.loads(pka_raw)
        if pka['base_report_sha256'] != artifact_sha or pka['input_structure_sha256'] != report['input_structure_sha256']:
            raise ValueError('PROPKA result is not bound to this pose and report')
        report['propka'] = pka
        report['propka_artifact_sha256'] = hashlib.sha256(pka_raw).hexdigest()
    report['artifact_sha256'] = artifact_sha
    return report


def selected_metrics(metrics, groups):
    """Keep common geometry and explicitly selected optional diagnostic values."""
    return {key: value for key, value in metrics.items()
            if ('mouse_conservation' in groups or not key.startswith('human_mouse_'))
            and ('ph_geometry' in groups or not (
                key.startswith(('binder_interface_his', 'binder_buried_interface_his', 'binder_his_'))
                or (key.startswith('h') and key[1:].split('_', 1)[0].isdigit())))}


def observation(record, source_ref, directory=None):
    """Capture one selected result's existing goal observation, never a new calculation."""
    from .campaign_objective import diagnostic_groups
    from .identity import RecordRef, digest as row_digest, require_digest
    from .schemas import to_jsonable
    context = active_context(record.target_id)
    groups = diagnostic_groups(context[0]) if context else set()
    if not groups:
        return None
    source = RecordRef.from_json(source_ref)
    if (source.kind != 'result' or source.local_id != record.result_id
            or source.row_sha256 != row_digest(to_jsonable(record))):
        raise ValueError('Goal observation source is not this exact result revision')
    body = {'kind': 'goal_diagnostics', 'result_ref': source.to_dict()}
    try:
        report = read_report(record, directory, include_propka='ph_geometry' in groups)
        if report is None:
            body.update(status='unavailable', failure_reason='No recorded diagnostic report')
        else:
            body.update(status=report['status'], artifact_sha256=require_digest(report['artifact_sha256']),
                        artifact_path=str(record.artifacts.get('target_diagnostics')
                                          or _path(record, context[1], directory)),
                        target_context_sha256=report['target_context_sha256'],
                        input_structure_sha256=report['input_structure_sha256'],
                        protocol_sha256=require_digest(report['protocol_sha256']), pose_source=report['pose_source'])
            if report['status'] == 'computed':
                if not isinstance(report.get('metrics'), dict):
                    raise ValueError('Computed goal diagnostics require a metric object')
                body['metrics'] = selected_metrics(report['metrics'], groups)
            elif report.get('failure'):
                body['failure_reason'] = report['failure']
            if 'ph_geometry' in groups:
                detail = report.get('detail') or {}
                if not isinstance(detail, dict):
                    raise ValueError('Goal diagnostic detail must be an object')
                missing = detail.get('histidine_sidechains_missing')
                if missing is not None:
                    body['histidine_sidechains_missing'] = missing
                if 'propka' in report:
                    body['propka'] = report['propka']
                    body['propka_artifact_sha256'] = require_digest(report['propka_artifact_sha256'])
        identity = row_digest(body)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        body = {'kind': 'goal_diagnostics', 'result_ref': source.to_dict(),
                'status': 'unavailable', 'failure_reason': f'{type(exc).__name__}: {exc}'[:200]}
        identity = row_digest(body)
    ref = RecordRef(source.archive_id, 'receipt', 'goal_diagnostics:' + identity, identity)
    from .observations.memory import row_view
    shown = row_view({**body, 'detail_ref': ref.to_dict()})
    return ref, body, shown


def propka_overlay(record, report_path, context):
    """Explicit CPU assessment; full sidecar retained, bounded summaries used by LLM."""
    import io
    import numpy as np
    from Bio.PDB import PDBIO
    base=json.loads(report_path.read_text())
    out=report_path.with_suffix('.propka.json')
    if out.exists():
        return out
    start=time.monotonic()
    import logging
    warnings=io.StringIO()
    handler=logging.StreamHandler(warnings);handler.setLevel(logging.WARNING)
    logger=logging.getLogger('propka');logger.addHandler(handler)
    report={'base_report_sha256':sha256(report_path), 'input_structure_sha256':base.get('input_structure_sha256'),
            'assumptions':'Independent titratable sites, empirical pKa, fixed coordinates for free partners; no affinity calibration.'}
    try:
        import propka.run
        if base['status']!='computed' or base['metrics']['interchain_clash_pairs_below_2A'] or not base['metrics']['heavy_atom_pairs_5A'] or base['metrics']['missing_expected_heavy_atoms']:
            raise ValueError('PROPKA requires a contacting, clash-free validated pose')
        structure=Path(record.artifacts['pdb_path'])
        if sha256(structure)!=base['input_structure_sha256']:
            raise ValueError('Pose changed since geometry assessment')
        identity=complex_identity(structure,_target_sequence(context['target']))
        model=read_protein(structure)
        tables={}
        for side in (None,identity['target_chain'],identity['binder_chain']):
            stream=io.StringIO(); writer=PDBIO()
            if side is not None and ',' in side:
                # Every physical target chain together is the free target (multichain context).
                from Bio.PDB import Select
                keep=set(side.split(','))
                class _Chains(Select):
                    def accept_chain(self, chain): return chain.id in keep
                writer.set_structure(model);writer.save(stream,_Chains())
            else:
                writer.set_structure(model if side is None else model[side]);writer.save(stream)
            molecule=propka.run.single('pose.pdb',stream=io.StringIO(stream.getvalue()),write_pka=False)
            groups=molecule.conformations['AVR'].groups
            tables[side]={(g.atom.chain_id,int(g.atom.res_num),g.type):
                          (float(g.pka_value),bool(g.non_covalently_coupled_groups or g.covalently_coupled_groups))
                          for g in groups if g.titratable}
        bound=tables[None];free={**tables[identity['target_chain']],**tables[identity['binder_chain']]}
        if bound.keys()!=free.keys(): raise ValueError('Bound/free titratable groups differ')
        low,high=context.get('diagnostics',{}).get('ph_values',[6.5,7.4])
        def partition(pka):
            return float((np.logaddexp(0,(pka-low)*math.log(10))-np.logaddexp(0,(pka-high)*math.log(10)))/math.log(10))
        values=[partition(bound[k][0])-partition(free[k][0]) for k in bound]
        if not all(math.isfinite(v) for v in values): raise ValueError('Nonfinite linkage proxy')
        from importlib.metadata import version
        report.update(status='computed', version=version('propka'), ph_low=low, ph_high=high,
                      linkage_log10_Ka_low_over_high_proxy=sum(values),
                      coupled_group_count=sum(bound[k][1] or free[k][1] for k in bound),
                      titratable_groups=len(bound),
                      protocol='propka-fixed-pose-independent-sites-v1',
                      implementation_sha256=sha256(Path(__file__)),
                      groups=[{'chain':k[0], 'residue':k[1], 'type':k[2],
                               'bound_pka':bound[k][0], 'free_pka':free[k][0],
                               'coupled':bound[k][1] or free[k][1],
                               'linkage_contribution':partition(bound[k][0])-partition(free[k][0])}
                              for k in sorted(bound)])
        # Independent perturbations give a conservative assumption envelope, not a confidence interval.
        report['pka_sensitivity'] = [
            {'independent_pka_shift':delta,
             'lower':sum(partition(bound[k][0]-delta)-partition(free[k][0]+delta) for k in bound),
             'upper':sum(partition(bound[k][0]+delta)-partition(free[k][0]-delta) for k in bound),
             'interpretation':'Worst-case independent pKa perturbation; not a calibrated uncertainty interval.'}
            for delta in (.5, 1.)]

    except Exception as exc:
        report.update(status='failed', failure={'exception':type(exc).__name__,'message':str(exc)[:400]})
    logger.removeHandler(handler)
    lines=warnings.getvalue().splitlines()
    report['native_warning_lines']=len(lines)
    report['native_warning_excerpt']=lines[:12]
    if lines: report['reliability']='Native protonation/model warnings; inspect before interpreting this proxy.'
    report['cpu_wall_s']=time.monotonic()-start
    write_json(out,report)
    return out


def bounded_propka(record, report_path, context, timeout_s):
    """CPU process with an explicit per-pose limit; never blocks a controller tick."""
    import multiprocessing
    out = report_path.with_suffix('.propka.json')
    if out.exists():
        return out
    process = multiprocessing.get_context('spawn').Process(
        target=propka_overlay, args=(record, report_path, context))
    start = time.monotonic()
    process.start()
    process.join(timeout_s)
    if process.is_alive():
        process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()
    if not out.exists():
        base = json.loads(report_path.read_text())
        write_json(out, {'base_report_sha256': sha256(report_path),
                        'input_structure_sha256': base.get('input_structure_sha256'),
                        'status': 'failed', 'cpu_wall_s': time.monotonic()-start,
                        'failure': {'exception': 'TimeoutOrProcessFailure',
                                    'message': f'PROPKA subprocess exit={process.exitcode}, limit={timeout_s}s'}})
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--context',required=True,type=Path)
    parser.add_argument('--propka',action='store_true')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--propka-timeout-s',type=float,default=300.)
    parser.add_argument('--watch-seconds',type=float,default=0.)
    parser.add_argument('--poll-seconds',type=float,default=30.)
    args=parser.parse_args(argv)
    if (args.limit < 0 or not 1 <= args.propka_timeout_s <= 3600
            or not 0 <= args.watch_seconds <= 604800 or not 1 <= args.poll_seconds <= 300):
        parser.error('Invalid diagnostic work/time limit')
    from .archive import Archive
    from .schemas import ResultRecord
    context,context_sha=load_context(args.context)
    deadline=time.monotonic()+args.watch_seconds
    processed=set()
    archive=Archive(args.archive)
    # An advisory observer must not alter the GPU archive streams or compete for GPUs.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import fcntl
    directory=args.archive/'target_diagnostics'
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.cpu-observer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            records=[r for r in archive.iter_records(ResultRecord)
                     if r.exit_status=='ok' and r.artifacts.get('pdb_path') and r.result_id not in processed]
            records.sort(key=lambda r:(r.method_family!='structure_refilter',r.result_id))
            if args.limit: records=records[:max(0,args.limit-len(processed))]
            for record in records:
                if args.watch_seconds and time.monotonic() >= deadline: break
                path=assess_record(record,context,context_sha,directory)
                if args.propka:
                    remaining = min(args.propka_timeout_s,max(1.,deadline-time.monotonic())) if args.watch_seconds else args.propka_timeout_s
                    bounded_propka(record,path,context,remaining)
                processed.add(record.result_id)
            if not args.watch_seconds or time.monotonic() >= deadline or (args.limit and len(processed)>=args.limit): break
            time.sleep(min(args.poll_seconds,max(0.,deadline-time.monotonic())))
    print(json.dumps({'assessed_records':len(processed),'propka_requested':args.propka,'output':str(directory)}))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
