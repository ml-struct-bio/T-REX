"""Fixtures and helpers that ``test_proton_encoding_prediction_context.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
import json
import time
import numpy as np
import pytest
from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.evaluation_policy import record_binding
from trex.proton import encoding
from trex.proton.registry import (
    CampaignView,
    admit_campaign_parents,
    campaign_parent_entries,
    load_parent,
    register_plan,
)
from trex.proton.structures import read_parent, child_input
from trex.tests.fixtures.proton_auto_admission import STRICT, build, review
from trex.tests.fixtures.proton_multichain import SIDE, atom


SIDE = {**SIDE, 'ARG': ('CB', 'CG', 'CD', 'NE', 'CZ', 'NH1', 'NH2')}


CHAIN_MAP = {'binder_chain': 'D', 'target_chains': ['A', 'B', 'C']}


BINDER = [('D', 1, 'LYS', (0.0, 5.0, 0.0)), ('D', 2, 'ASP', (60.0, 5.0, 0.0)), ('D', 3, 'GLY', (100.0, 0.0, 0.0))]


def write(path, residues, *, backbone_only_chain=None, shift=0.0):
    (rows, serial) = ([], 0)
    for (chain, number, resname, (x, y, z)) in residues:
        names = ('N', 'CA', 'C', 'O') + (() if chain == backbone_only_chain else SIDE[resname])
        for (k, name) in enumerate(names):
            serial += 1
            rows.append(atom(serial, name, resname, chain, number, x + 0.3 * k + shift, y, z))
    path.write_text('\n'.join(rows) + '\nEND\n')
    return path


def report_for(tmp_path, design_sha, prediction, *, name='L', chain_map=CHAIN_MAP, prediction_sha=None):
    path = tmp_path / f'{name}_af2_refilter_result.json'
    path.write_text(json.dumps({'metrics': {'predicted_pdb': str(prediction)}, 'prediction_sha256': prediction_sha or file_sha256(prediction), 'execution_input': {'input_sha256': design_sha, 'seed': 0}, 'metric_audit': {'metric_reference_sha256': design_sha}, 'prediction_chains': {'binder_chain': chain_map['binder_chain'], 'target_chains': chain_map['target_chains']}}))
    return (path, file_sha256(path))


def poses(tmp_path, target, binder=BINDER):
    design = write(tmp_path / 'design_backbone_only.pdb', target + binder, backbone_only_chain='D')
    prediction = write(tmp_path / 'af2_prediction.pdb', target + binder, shift=0.7)
    return (design, prediction)


TARGET = [(c, n, name, (60.0 * i + 3.8 * (n - 1), 0.0, 0.0)) for (i, c) in enumerate('ABC') for (n, name) in ((1, 'ALA'), (2, 'GLY'))]


def _parent_with_L(tmp_path, monkeypatch, *, family, backbone_only=True):
    """A trimer campaign root of ``family`` with complete canonical L whose report names its AF2 prediction."""
    from trex.schemas import ActionCandidate, ResultRecord, to_jsonable
    from trex.identity import RecordRef
    tmp_path.mkdir(parents=True, exist_ok=True)
    (controller, target, binder) = build(tmp_path, monkeypatch)
    design = write(tmp_path / 'design.pdb', target + BINDER, backbone_only_chain='D' if backbone_only else None)
    candidate = ActionCandidate(candidate_id='cand_d40', parent_result_id=None, method_family=family, config_delta={'resource_lease': {'max_worker_gpu_h': 0.1, 'lease_expires_at': time.time() + 600}}, hypothesis_refs=[])
    controller.archive.append(candidate)
    controller.reserve_candidates([candidate], request_id='wave_d40')
    controller.archive.append(ResultRecord('row_d40', [candidate.candidate_id], 'trimer_fixture', family,  {},   0.001, 'ok', {'final_emission_ordinal': '0'}, {'pdb_path': str(design)}))
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    state = controller.ledger.read()
    oid = next((o for (o, obs) in state['obligations'].items() if obs['status'] == 'queued'))
    obs = state['obligations'][oid]
    frozen = obs['frozen_input']
    prediction = write(tmp_path / 'af2_prediction.pdb', target + BINDER, shift=0.7)
    (report, report_sha) = report_for(tmp_path, frozen['file_sha256'], prediction)
    controller.ledger.claim_evaluation(oid, token='tok')
    row = ResultRecord('L_d40', [f'tranche_L_{oid}_a1'], 'trimer_fixture', 'structure_refilter',  dict(STRICT),   0.001, 'ok', {**record_binding(controller.evaluation_policy), 'evaluation_status': 'complete', 'observation_profile': controller.observation_profile, 'canonical_primary': 'true', 'molecule_key': obs['molecule_key'], 'scoring_protocol_status': 'verified', 'tranche_obligation_id': oid}, {'af2_report_path': str(report), 'af2_report_sha256': report_sha})
    controller.archive.append(row)
    controller.ledger.finish_evaluation(oid, token='tok', cumulative_gpu_h=0.001, receipt_ref=RecordRef(controller.origin, 'result', row.result_id, digest(to_jsonable(row))).to_dict(), evaluation_key=digest(['ek', 'd40']))
    review(controller, tmp_path, frozen['file_sha256'], 'clear')
    return (controller, frozen, prediction)


def _prepared(controller, parent, tmp_path, family, encoding_context):
    from trex.proton.plans import build_plan
    from trex.proton.profiles import STRUCTURAL_OFF_PROFILE_ID, profile
    from trex.proton.registry import current_source_hashes
    root = tmp_path / f"prepared_{family}_{(encoding_context or {}).get('profile_id', 'design')}"
    (root / family).mkdir(parents=True)
    manifest = tmp_path / 'runtime_manifest.json'
    manifest.write_text(json.dumps({'schema': 'trex.proton-runtime.v1'}))
    (root / 'encoded_context.npz').write_bytes(b'tables')
    context = {'encoded_context_id': digest(['ctx', encoding_context]), 'encoded_context_sha256': file_sha256(root / 'encoded_context.npz'), 'parent_sha256': parent['frozen_parent']['sha256'], 'adapter_source_hashes': current_source_hashes()}
    if encoding_context is not None:
        context['encoding_context'] = encoding_context
    (root / 'context.json').write_text(json.dumps(context))
    (root / 'request.json').write_text(json.dumps({'mode': 'prepare_centers', 'parent_registration_sha256': parent['sha256'], 'parent_sha256': parent['frozen_parent']['sha256'], 'runtime_manifest': str(manifest), 'runtime_manifest_sha256': file_sha256(manifest), 'cpu_threads': 4}))
    (root / 'run_result.json').write_text(json.dumps({'status': 'prepared'}))
    sites = [{'binder_position': 0, 'native_res_id': 1, 'context_position': 6, 'placement_gap': -1.0}]
    plan = build_plan(profile(STRUCTURAL_OFF_PROFILE_ID), family=family, context=context, potts_table_hash=digest('tables'), scans=[[s] for s in sites], sites=sites, pins=[{'position': 6}], designable_context=[8], designable_binder=[2], cap=3, allowed=[0], pinned_assignment=[0], normalization={'sdH': 1.0, 'sdSel': 1.0}, criteria_template={}, target_chains=('A', 'B', 'C'), encoding_context=encoding_context)
    plan['comparison_group_id'] = digest(plan)
    (root / family / 'center_plan.json').write_text(json.dumps(plan))
    (root / family / 'pinned_baseline.json').write_text(json.dumps({'kind': 'counterfactual_pinned_baseline'}))
    return (root, plan)


def _d40_outputs(tmp_path, *, drop_context=False, drop_plan_context=False, drop_request_fields=False):
    """A native output directory of one trimer H plan encoded on its AF2 prediction (the reader the controller
    and the L bridge use must not re-read the backbone-only design with heavy atoms required)."""
    from trex.proton import profiles
    from trex.proton.contracts import arm_key, canonical_edit_receipt, paired_arms
    from trex.identity import molecule_key
    root = tmp_path / 'outputs'
    root.mkdir(parents=True)
    design = write(tmp_path / 'design.pdb', TARGET + BINDER, backbone_only_chain='D')
    prediction = write(tmp_path / 'prediction.pdb', TARGET + BINDER, shift=0.7)
    design_parent = read_parent(design, 'D', ('A', 'B', 'C'), require_sidechains=False)
    context_fields = {'profile_id': encoding.AF2_PREDICTION, 'decision': encoding.DECISION, 'encoding_pose_sha256': file_sha256(prediction), 'design_pose_sha256': file_sha256(design), 'metric_reference_sha256': file_sha256(design), 'child_input_basis': 'frozen_design_pose_backbone'}
    modern = profiles.profile(profiles.STRUCTURAL_OFF_PROFILE_ID)
    request = {'parent_pdb': str(design), 'parent_sha256': file_sha256(design), 'binder_chain': 'D', 'families': ['H'], **profiles.request_fields(modern, ['A', 'B', 'C'])}
    if not drop_request_fields:
        request.update(encoding_context_profile=encoding.AF2_PREDICTION, encoding_pose_pdb=str(prediction), encoding_pose_sha256=file_sha256(prediction))
    (root / 'request.json').write_text(json.dumps(request))
    (root / 'encoded_context.npz').write_bytes(b'fixture')
    context = {'parent_sha256': request['parent_sha256'], 'encoded_context_id': 'context', 'encoded_context_sha256': file_sha256(root / 'encoded_context.npz')}
    if not drop_context:
        context['encoding_context'] = context_fields
    (root / 'context.json').write_text(json.dumps(context))
    plan = {'context_hash': 'context', 'arms': paired_arms(), 'family': 'H', 'desired_direction': 'low_pH_OFF', 'center_tokens': {'target': 'HIS-S', 'alternative': ['HIS-P']}, 'solver_profile_id': profiles.STRUCTURAL_OFF_PROFILE_ID, 'solver_profile_sha256': profiles.FROZEN_SHA256[profiles.STRUCTURAL_OFF_PROFILE_ID], 'chosen_site': {'binder_position': 0}, 'designable_binder_positions': [1], 'canonical_edit_cap': 2}
    if not drop_plan_context:
        plan['encoding_context'] = context_fields
    group = digest(plan)
    plan['comparison_group_id'] = group
    (root / 'H').mkdir()
    (root / 'H' / 'center_plan.json').write_text(json.dumps(plan))
    for arm in paired_arms():
        key = arm_key(group, arm)
        d = root / 'H' / key
        d.mkdir()
        edits = canonical_edit_receipt('KDG', 'HEG', {0: 'H'}, [1], cap=2)
        edits.pop('canonical_edit_cap_exceeded')
        data = {**arm, **edits, 'design_key': key, 'comparison_group_id': group, 'canonical_sequence': 'HEG', 'molecule_key': molecule_key('HEG'), 'status': 'complete', **child_input(design_parent, 'D', 'HEG', d / 'child_input.pdb')}
        (d / 'receipt.json').write_text(json.dumps(data))
    return (root, design)
