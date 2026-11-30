"""Fixtures and helpers that ``test_proton_auto_admission.py`` shares with other test modules."""

from trex.schemas import ActionCandidate
import json
import time
from dataclasses import replace
import pytest
from trex.archive import Archive
from trex.af2_observation import file_sha256
from trex.execution.tranche_controller import TrancheController
from trex.identity import RecordRef, digest
from trex.output_identity import chain_sequences
from trex.proton.profiles import FROZEN_SHA256, STRUCTURAL_OFF_PROFILE_ID
from trex.proton.registry import admit_campaign_parents, load_parent
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint, to_jsonable
from trex.tests.fixtures.proton_multichain import write_complex


STRICT = {'pLDDT': 92.0, 'iPAE': 0.2, 'binder_scRMSD': 1.2, 'iptm': 0.55}


PH_P1 = {'pLDDT': 85.0, 'iPAE': 0.4, 'binder_scRMSD': 2.0, 'iptm': 0.83}


class Roots:

    def __init__(self, clusters):
        (self.clusters, self.receipt) = (clusters, {'fixture': True})

    def cluster_of(self, ref):
        return self.clusters.get(ref['local_id'])


def build(tmp_path, monkeypatch, *, modern=True):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign' if modern else 'target_frame_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned' if modern else 'canonical_af2_target_aligned')
    chains = ['A', 'B', 'C'] if modern else ['A']
    binder = 'D' if modern else 'B'
    target = [(c, n, name, (60.0 * i + 3.8 * (n - 1), 0.0, 0.0)) for (i, c) in enumerate(chains) for (n, name) in ((1, 'ALA'), (2, 'GLY'))]
    target_pdb = write_complex(tmp_path / 'target.pdb', target)
    mapping = [{'pdb': [c, n, '', name], 'canonical': k} for (k, (c, n, name, _)) in enumerate(target, 1)]
    profile = {'target_id': 'trimer_fixture', 'target_chains': chains, 'scope': 'fixture', 'structure_sha256': file_sha256(target_pdb), 'sequence_sha256': digest({c: list(chain_sequences(target_pdb)[c]) for c in chains}), 'residue_mapping': mapping, 'mapping_sha256': digest(mapping)}
    config = {'schema': 'trex.tranche-controller', 'mode': 'fixed_qualification', 'total_gpu_h': 10.0, 'canonical_evaluation_attempt_cap_s': 60, 'observation_profile': 'canonical_af2_binder_aligned' if modern else 'canonical_af2_target_aligned', 'target_profile': profile, 'evaluator_profile': {f'{k}_sha256': digest(k) for k in ['revision', 'weights', 'settings']}, 'proton': {'limits': {'gpu_h': 1.0, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, 'L_cpu_threads': 4, **({'solver_profile_sha256': FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID]} if modern else {})}}
    archive = Archive(tmp_path / 'archive')
    controller = TrancheController(archive, target=TargetConstraint('trimer_fixture', 'receptor', chain_ids=chains), target_pdb=target_pdb, config=config)
    controller.ledger.qualify_evaluator(receipt_sha256=digest('fixture'), healthy=True)
    return (controller, target, binder)


def add_design(controller, target, binder, tmp_path, name, *, family='complexa_beam', parent=None, parent_ref=None):
    design = write_complex(tmp_path / f'{name}.pdb', target + [(binder, n, 'ALA', (1.0 + n, 5.0, 0.0)) for n in (1, 2, 3)] if name == 'd0' else target + [(binder, n, 'ALA', (1.0 + n, 5.0, 0.0)) for n in (1, 2)] + [(binder, 3, 'GLY', (4.0, 5.0, 0.0))])
    candidate = ActionCandidate(candidate_id=f'cand_{name}', parent_result_id=parent, method_family=family, config_delta={'resource_lease': {'max_worker_gpu_h': 0.1, 'lease_expires_at': time.time() + 600}}, intent_contract={'execution_parent_ref': parent_ref} if parent_ref else {}, hypothesis_refs=[])
    controller.archive.append(candidate)
    controller.reserve_candidates([candidate], request_id=f'wave_{name}')
    record = ResultRecord(f'row_{name}', [candidate.candidate_id], 'trimer_fixture', family,  {},   0.001, 'ok', {'final_emission_ordinal': '0'}, {'pdb_path': str(design)})
    controller.archive.append(record)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    return (record, design)


def complete_L(controller, tmp_path, metrics, name):
    state = controller.ledger.read()
    oid = next((o for (o, obs) in state['obligations'].items() if obs['status'] == 'queued'))
    obs = state['obligations'][oid]
    controller.ledger.claim_evaluation(oid, token=f'tok_{name}')
    report = tmp_path / f'report_{name}.json'
    report.write_text(json.dumps({'fixture': name}))
    row = ResultRecord(f'L_{name}', [f'tranche_L_{oid}_a1'], 'trimer_fixture', 'structure_refilter',  dict(metrics),   0.001, 'ok', {'evaluation_status': 'complete', 'observation_profile': controller.observation_profile, 'canonical_primary': 'true', 'molecule_key': obs['molecule_key'], 'scoring_protocol_status': 'verified', 'tranche_obligation_id': oid}, {'af2_report_path': str(report), 'af2_report_sha256': file_sha256(report)})
    from trex.evaluation_policy import record_binding
    row = replace(row, bins={**row.bins, **record_binding(controller.evaluation_policy)})
    controller.archive.append(row)
    controller.ledger.finish_evaluation(oid, token=f'tok_{name}', cumulative_gpu_h=0.001, receipt_ref=RecordRef(controller.origin, 'result', row.result_id, digest(to_jsonable(row))).to_dict(), evaluation_key=digest(['ek', name]))
    return (oid, obs)


def review(controller, tmp_path, subject, status, name='review'):
    evidence = tmp_path / f'{name}_evidence.txt'
    evidence.write_text('reviewed trimer geometry')
    directory = controller.archive.root / 'proton_registry' / 'geometry_reviews'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f'{name}.json').write_text(json.dumps({'schema': 'trex.full-target-geometry-review.v1', 'subject_sha256': subject, 'target_profile_sha256': digest(controller.target_profile), 'status': status, 'review': {'reviewer': 'fixture', 'rationale': 'explicit trimer geometry review', 'files': {str(evidence): file_sha256(evidence)}}}))


@pytest.fixture
def trimer(tmp_path, monkeypatch):
    (controller, target, binder) = build(tmp_path, monkeypatch)
    (record, design) = add_design(controller, target, binder, tmp_path, 'd0')
    (oid, obs) = complete_L(controller, tmp_path, STRICT, 'd0')
    return (controller, target, binder, obs)


def admitted(trimer, tmp_path):
    (controller, target, binder, obs) = trimer
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'clear')
    [entry] = admit_campaign_parents(controller)['entries']
    return (controller, load_parent(controller, entry['registration_id']))


def prepared(controller, parent, tmp_path, family, *, profile_id=STRUCTURAL_OFF_PROFILE_ID, chains=('A', 'B', 'C')):
    from trex.proton.plans import build_plan
    from trex.proton.profiles import profile
    root = tmp_path / f'prepared_{family}_{profile_id}'
    (root / family).mkdir(parents=True)
    manifest = tmp_path / 'runtime_manifest.json'
    manifest.write_text(json.dumps({'schema': 'trex.proton-runtime.v1'}))
    (root / 'encoded_context.npz').write_bytes(b'tables')
    from trex.proton.registry import current_source_hashes
    (root / 'context.json').write_text(json.dumps({'encoded_context_id': digest('ctx'), 'encoded_context_sha256': file_sha256(root / 'encoded_context.npz'), 'parent_sha256': parent['frozen_parent']['sha256'], 'adapter_source_hashes': current_source_hashes()}))
    (root / 'request.json').write_text(json.dumps({'mode': 'prepare_centers', 'parent_registration_sha256': parent['sha256'], 'parent_sha256': parent['frozen_parent']['sha256'], 'runtime_manifest': str(manifest), 'runtime_manifest_sha256': file_sha256(manifest), 'cpu_threads': 4}))
    (root / 'run_result.json').write_text(json.dumps({'status': 'prepared'}))
    sites = [{'binder_position': i, 'native_res_id': i + 1, 'context_position': 6 + i, 'placement_gap': -1.0} for i in range(len(family.split('+')))]
    plan = build_plan(profile(profile_id), family=family, context={'encoded_context_id': digest('ctx')}, potts_table_hash=digest('tables'), scans=[[s] for s in sites], sites=sites, pins=[{'position': 6}], designable_context=[8], designable_binder=[2], cap=3, allowed=[0], pinned_assignment=[0], normalization={'sdH': 1.0, 'sdSel': 1.0}, criteria_template={}, target_chains=chains)
    plan['comparison_group_id'] = digest(plan)
    (root / family / 'center_plan.json').write_text(json.dumps(plan))
    (root / family / 'pinned_baseline.json').write_text(json.dumps({'kind': 'counterfactual_pinned_baseline'}))
    (root / family / 'normalization_diagnostics.json').write_text(json.dumps({'comparison_group_id': plan['comparison_group_id'], 'selective_axis': 'informative', 'stability_axis': 'informative', 'selective_axis_informative': True, 'stability_axis_informative': True}))
    return root
