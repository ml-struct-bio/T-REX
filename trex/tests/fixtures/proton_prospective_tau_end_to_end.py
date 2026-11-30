"""Fixtures and helpers that ``test_proton_prospective_tau_end_to_end.py`` shares with other test modules."""

from trex.schemas import ActionCandidate
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from trex.af2_observation import file_sha256
from trex.af2_protocol import refilter_protocol
from trex.archive import Archive
from trex.evaluation_policy import ResolvedEvaluationPolicy, legacy_baseline, record_binding
from trex.execution.tranche_controller import TrancheController
from trex.identity import RecordRef, digest, molecule_key
from trex.output_identity import chain_sequences
from trex.proton.contracts import arm_key, paired_arms
from trex.proton.profiles import FROZEN_SHA256, STRUCTURAL_OFF_PROFILE_ID
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint, to_jsonable
from trex.success_criteria import passes_strict_thresholds
from trex.tests.fixtures.proton_multichain import atom


PROTOCOL = refilter_protocol('af2_refold', model_names=['model_1_multimer_v3'], num_recycles=3, use_initial_guess=True)


PROVENANCE = {'source_files': {'trex/af2_refilter_runner.py': digest('src')}, 'runner_files': {'runner': digest('runner')}, 'weights': {'model_1_multimer_v3': {'sha256': digest('weights')}}}


EVALUATOR = {'revision_sha256': digest({'source_files': PROVENANCE['source_files'], 'runner_files': PROVENANCE['runner_files']}), 'weights_sha256': digest({k: v['sha256'] for (k, v) in PROVENANCE['weights'].items()}), 'settings_sha256': digest({'prediction': PROTOCOL, 'observation_profile': 'canonical_af2_binder_aligned', 'rmsd_definition': 'binder_cofold_self_aligned_CA_RMSD_A'})}


SCOPE = 'TRIMER_FIXTURE_SCOPE'


FROZEN_EVALUATION_POLICY = ResolvedEvaluationPolicy('canonical_af2_binder_aligned', legacy_baseline())


TARGET = [(c, n, name, (60.0 * i + 3.8 * (n - 1), 0.0, 0.0)) for (i, c) in enumerate('ABC') for (n, name) in ((1, 'ALA'), (2, 'GLY'))]


AA3 = {'A': 'ALA', 'G': 'GLY', 'D': 'ASP', 'K': 'LYS', 'H': 'HIS', 'E': 'GLU'}


PARENT_L = {'pLDDT': 92.0, 'iPAE': 0.2, 'scRMSD': 1.2, 'ipTM': 0.85}


CHILD_L = {'pLDDT': 86.0, 'iPAE': 0.3, 'scRMSD': 2.0, 'ipTM': 0.78}


PAD = 'A' * 9


PARENT_SEQ = 'AAA' + PAD


ARM_SEQUENCES = {k: v + PAD for (k, v) in {(0.0, 0): 'HAD', (0.0, 1): 'HAK', (0.3, 0): 'HDA', (0.3, 1): 'HDD', (0.4, 0): 'HDK', (0.4, 1): 'HKA', (0.5, 0): 'HKD', (0.5, 1): 'HKK'}.items()}


FILLERS = {'f1': ('AGD' + PAD, 'r2'), 'f2': ('AKA' + PAD, 'r3'), 'f3': ('DAG' + PAD, 'r2'), 'f4': ('KAA' + PAD, 'r3')}


TAU = {'pLDDT': 8.0, 'ipTM': 0.1, 'scRMSD': 1.0}


def write_pdb(path, binder):
    (rows, serial) = ([], 0)
    residues = TARGET + [('D', n, AA3[aa], (1.0 + n, 5.0, 0.0)) for (n, aa) in enumerate(binder, 1)]
    side = {'ALA': ('CB',), 'GLY': (), 'ASP': ('CB', 'CG', 'OD1', 'OD2'), 'LYS': ('CB', 'CG', 'CD', 'CE', 'NZ'), 'HIS': ('CB', 'CG', 'ND1', 'CD2', 'CE1', 'NE2'), 'GLU': ('CB', 'CG', 'CD', 'OE1', 'OE2')}
    for (chain, number, name, (x, y, z)) in residues:
        for (k, atom_name) in enumerate(('N', 'CA', 'C', 'O') + side[name]):
            serial += 1
            rows.append(atom(serial, atom_name, name, chain, number, x + 0.3 * k, y, z))
    path.write_text('\n'.join(rows) + '\nEND\n')
    return path


def fake_verify(report, directory):
    return dict(report['fixture_raw'])


def write_report(directory, frozen, *, seed, metrics, binder):
    directory.mkdir(parents=True, exist_ok=True)
    mapping = [{'role': 'target', 'aa': aa} for c in 'ABC' for aa in 'AG'] + [{'role': 'binder', 'aa': aa} for aa in binder]
    report = {'input_pdb': frozen['path'], 'observation_profile': 'canonical_af2_binder_aligned', 'resolved_evaluation_policy': FROZEN_EVALUATION_POLICY.document(), 'scoring_protocol': PROTOCOL, 'evaluator_provenance': PROVENANCE, 'execution_input': {'input_sha256': frozen['file_sha256'], 'seed': seed, 'target_chain': 'A,B,C', 'binder_chain': 'D', 'observation_profile': 'canonical_af2_binder_aligned'}, 'metric_audit': {'metric_reference_sha256': frozen['reference_sha256'], 'metric_reference_pdb': frozen['reference_path'], 'prepared_features_sha256': digest('features'), 'prepared_msa_sha256': digest('msa'), 'prepared_template_sha256': digest('template'), 'reference_atom_map_sha256': digest('atom_map'), 'rmsd_definition': 'binder_cofold_self_aligned_CA_RMSD_A', 'input_residue_map': mapping}, 'metrics': {'iptm': metrics['ipTM']}, 'fixture_raw': {'plddt': metrics['pLDDT'] / 100, 'i_pae': metrics['iPAE'], 'binder_scrmsd_ca': metrics['scRMSD']}}
    path = directory / 'af2_refilter_result.json'
    path.write_text(json.dumps(report))
    return path


BLINDED = {'prospective_tau_blinding': True, 'tau_calibration': {'enabled': True}}


class Campaign:

    def __init__(self, tmp_path, monkeypatch, *, proton_extra=None):
        import trex.af2_observation
        import trex.observations.ingest
        import trex.observations.protocols
        monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
        monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned')
        monkeypatch.setattr(trex.af2_observation, 'verify_observation', fake_verify)
        monkeypatch.setattr(trex.observations.ingest, 'verify_observation', fake_verify)
        monkeypatch.setattr(trex.observations.protocols, '_adapter_registered', lambda family: True)
        self.tmp = tmp_path
        self.target_pdb = write_pdb(tmp_path / 'target.pdb', '')
        mapping = [{'pdb': [c, n, '', name], 'canonical': k} for (k, (c, n, name, _)) in enumerate(TARGET, 1)]
        profile = {'target_id': 'trimer_fixture', 'target_chains': ['A', 'B', 'C'], 'scope': SCOPE, 'structure_sha256': file_sha256(self.target_pdb), 'sequence_sha256': digest({c: list(chain_sequences(self.target_pdb)[c]) for c in 'ABC'}), 'residue_mapping': mapping, 'mapping_sha256': digest(mapping)}
        self.config = {'schema': 'trex.tranche-controller', 'mode': 'fixed_qualification', 'total_gpu_h': 10.0, 'canonical_evaluation_attempt_cap_s': 60, 'observation_profile': 'canonical_af2_binder_aligned', 'target_profile': profile, 'evaluator_profile': EVALUATOR, 'proton': {'limits': {'gpu_h': 1.0, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, 'L_cpu_threads': 4, 'solver_profile_sha256': FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID], **(BLINDED if proton_extra is None else proton_extra)}}
        self.config['resolved_evaluation_policy'] = FROZEN_EVALUATION_POLICY.document()
        self.archive = Archive(tmp_path / 'archive')
        self.target = TargetConstraint('trimer_fixture', 'receptor', chain_ids=['A', 'B', 'C'])
        self.controller = TrancheController(self.archive, target=self.target, target_pdb=self.target_pdb, config=self.config)
        self.controller.ledger.qualify_evaluator(receipt_sha256=digest('fixture'), healthy=True)
        self.controller.config['proton'].update(python=sys.executable, python_sha256=file_sha256(Path(sys.executable)))
        (self.records, self.sequences) = ({}, {})

    @property
    def root(self):
        return self.archive.root

    def ref(self, record):
        return RecordRef(self.controller.origin, 'result', record.result_id, digest(to_jsonable(record))).to_dict()

    def generator(self, name, binder, family='complexa_beam'):
        design = write_pdb(self.tmp / f'{name}.pdb', binder)
        candidate = ActionCandidate(candidate_id=f'cand_{name}', parent_result_id=None, method_family=family, config_delta={'resource_lease': {'max_worker_gpu_h': 0.1, 'lease_expires_at': time.time() + 600}}, hypothesis_refs=[])
        self.archive.append(candidate)
        self.controller.reserve_candidates([candidate], request_id=f'wave_{name}')
        record = ResultRecord(f'row_{name}', [candidate.candidate_id], 'trimer_fixture', family,  {},   0.001, 'ok', {'final_emission_ordinal': '0', 'binder_sequence': binder}, {'pdb_path': str(design)})
        self.archive.append(record)
        self.controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
        (self.records[name], self.sequences[name]) = (record, binder)
        return record

    def obligation_of(self, record):
        state = self.controller.ledger.read()
        ref = self.ref(record)
        return next((o for o in state['obligations'].values() if o['source_ref'] == ref))

    def complete_L(self, record, metrics, name):
        obligation = self.obligation_of(record)
        oid = obligation['obligation_id']
        binder = record.bins['binder_sequence']
        self.controller.ledger.claim_evaluation(oid, token=f'tok_{name}')
        report = write_report(self.tmp / f'L_{name}', obligation['frozen_input'], seed=0, metrics=metrics, binder=binder)
        prediction = self.tmp / f'L_{name}' / 'prediction.pdb'
        prediction.write_text(Path(obligation['frozen_input']['path']).read_text())
        key = digest(['evaluation', oid])
        strict = passes_strict_thresholds(pLDDT=metrics['pLDDT'], iPAE=metrics['iPAE'], binder_scRMSD=metrics['scRMSD'])
        proton = {k: record.bins[k] for k in ('proton_design_key', 'comparison_group_id', 'proton_lambda', 'proton_solver_seed', 'origin_parent_key', 'root_ref') if k in record.bins}
        row = ResultRecord(f'L_{name}', [f'tranche_L_{oid}_a1'], 'trimer_fixture', 'structure_refilter',  {'pLDDT': metrics['pLDDT'], 'iPAE': metrics['iPAE'], 'binder_scRMSD': metrics['scRMSD'], 'iptm': metrics['ipTM']},   0.001, 'ok', {**record_binding(self.controller.evaluation_policy), 'evaluation_status': 'complete', 'observation_profile': 'canonical_af2_binder_aligned', 'canonical_primary': 'true', 'molecule_key': obligation['molecule_key'], 'scoring_protocol_status': 'verified', 'tranche_obligation_id': oid, 'evaluation_key': key, 'canonical_evaluation_class': 'strict' if strict else 'valid_nonstrict', 'archive_id': self.controller.origin, **proton}, {'af2_report_path': str(report), 'af2_report_sha256': file_sha256(report), 'pdb_path': str(prediction), 'pdb_sha256': file_sha256(prediction)})
        self.archive.append(row)
        self.controller.ledger.finish_evaluation(oid, token=f'tok_{name}', cumulative_gpu_h=0.001, receipt_ref=self.ref(row), evaluation_key=key)
        return row


def admit_parent(c):
    from trex.proton.registry import admit_campaign_parents, load_parent
    from trex.tests.fixtures.proton_auto_admission import review
    record = c.generator('d0', PARENT_SEQ)
    c.complete_L(record, PARENT_L, 'd0')
    review(c.controller, c.tmp, c.obligation_of(record)['frozen_input']['file_sha256'], 'clear')
    entry = next((e for e in admit_campaign_parents(c.controller)['entries'] if e['status'] == 'admissible'))
    return load_parent(c.controller, entry['registration_id'])


def run_block(c, parent, family='H'):
    """Register the plan, reserve the 8-arm block, archive its native arms and drain their L."""
    from trex.proton.registry import bind_candidate, register_plan
    from trex.tests.fixtures.proton_auto_admission import prepared
    plan = register_plan(c.controller, parent_id=parent['registration_id'], family=family, prepared_root=prepared(c.controller, parent, c.tmp, family))
    group = plan['comparison_group_id']
    candidate = ActionCandidate(candidate_id=f'block_{family}', parent_result_id=parent['local_ref']['local_id'], method_family='proton_pottsmpnn_redesign', config_delta={'max_outputs': 8, 'center_plan_id': group, 'resource_lease': {'max_worker_gpu_h': 0.1, 'lease_expires_at': time.time() + 600, 'verified_max_outputs': 8}}, hypothesis_refs=[])
    candidate = bind_candidate(c.controller, candidate)
    from dataclasses import replace
    from trex.proton.contracts import family_stage
    authority = candidate.intent_contract['proton_execution']
    request = {k: v for (k, v) in authority['request'].items() if k != 'conditions'}
    request['mode'] = 'paired_qualification'
    authority = {**authority, 'request': request, 'design_keys': [arm_key(group, arm) for arm in paired_arms()]}
    candidate = replace(candidate, intent_contract={'proton_execution': authority})
    c.archive.append(candidate)
    lease = candidate.config_delta['resource_lease']
    contract = {'comparison_group_id': group, 'design_keys': authority['design_keys'], 'cpu_cap_core_h': lease['max_worker_gpu_h'] * request['cpu_threads'], 'parent_registration_sha256': request['parent_registration_sha256'], 'center_plan_sha256': request['center_plan_sha256'], 'stage': family_stage(family), 'family': family, 'origin_parent_key': authority['origin_parent_key'], 'cpu_cost_basis': 'allocated_worker_wall_hours_times_reserved_threads'}
    c.controller.ledger.reserve_wave(request_id=f'wave_block_{family}', launches=[{'candidate_id': candidate.candidate_id, 'native_cap_gpu_h': lease['max_worker_gpu_h'], 'lease_expires_at': lease['lease_expires_at'], 'paired_contract': contract}], families={candidate.candidate_id: candidate.method_family})
    c.controller.ledger.materialize_pilot_budgets()
    registration = Path(parent['path'])
    arms = {}
    for (ordinal, arm) in enumerate(paired_arms()):
        key = arm_key(group, arm)
        (lam, seed) = (arm['lambda'], arm['solver_seed'])
        binder = ARM_SEQUENCES[lam, seed]
        pdb = write_pdb(c.tmp / f'arm_{lam}_{seed}.pdb', binder)
        tokens = ['HIS-S', {'A': 'ALA', 'D': 'ASP-D', 'K': 'LYS'}[binder[1]], 'ASP-P' if (lam, seed) == (0.3, 1) else {'A': 'ALA', 'D': 'ASP-D', 'K': 'LYS'}[binder[2]]] + ['ALA'] * len(PAD)
        receipt = {'design_key': key, 'comparison_group_id': group, 'lambda': lam, 'solver_seed': seed, 'status': 'complete', 'molecule_key': molecule_key(binder), 'canonical_sequence': binder, 'canonical_edits': [{'binder_position': i, 'from': 'A', 'to': aa} for (i, aa) in enumerate(binder) if aa != 'A'], 'canonical_edit_count': sum((aa != 'A' for aa in binder)), 'canonical_edit_cap': 3, 'H_stab': lam * 10 + seed * 0.1, 'selective_energy': -lam * 10 - seed * 0.05, 'final_potts_energy': -20 + lam, 'standardized_delta_H_stab': lam, 'standardized_delta_selective': -lam, 'token_sequence': tokens, 'interface_linkage_diagnostic': {'self': -lam, 'binder_neighbors': 0.0, 'target_neighbors': 0.0}}
        receipt_path = c.tmp / f'receipt_{lam}_{seed}.json'
        receipt_path.write_text(json.dumps(receipt))
        record = ResultRecord(digest([candidate.candidate_id, key]), [candidate.candidate_id], 'trimer_fixture', 'proton_pottsmpnn_redesign',  {},   0.0, 'ok', {'needs_canonical_score_conversion': '1', 'final_emission_ordinal': str(ordinal), 'binder_sequence': binder, 'proton_design_key': key, 'comparison_group_id': group, 'proton_lambda': str(lam), 'proton_solver_seed': str(seed), 'proton_arm_status': 'complete', 'origin_parent_key': parent['origin_parent_key'], 'root_ref': json.dumps(parent['root_ref'], sort_keys=True), 'experimental_pH_selectivity': 'unmeasured'}, {'sequence': binder, 'pdb_path': str(pdb), 'metric_reference_pdb': str(pdb), 'proton_receipt': str(receipt_path), 'proton_receipt_sha256': file_sha256(receipt_path), 'parent_registration': str(registration), 'parent_registration_sha256': file_sha256(registration)})
        c.archive.append(record)
        arms[lam, seed] = record
    c.controller.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    for ((lam, seed), record) in arms.items():
        metrics = dict(CHILD_L, pLDDT=70.0) if (lam, seed) == (0.4, 1) else CHILD_L
        c.complete_L(record, metrics, f'arm_{lam}_{seed}')
    return (group, arms)


def run_repeats(c):
    """Execute every queued calibration repeat through the real dispatch/parse/ingest/settle path."""
    from trex.campaign.runtime import WorkerSlot
    from trex.execution.worker_accounting import append_charged_result
    from trex.observations import ledger as observation_ledger
    from trex.observations.backends import LAUNCH_SCHEMA, _write_launch, parse_af2
    from trex.output_parsers.types import ParserContext
    done = []
    for candidate in c.controller.observation_candidates():
        oid = candidate.config_delta['observation_id']
        out = c.tmp / 'workers' / candidate.candidate_id
        c.controller.guarded_dispatch(candidate, lambda : (SimpleNamespace(pid=os.getpid()), out, '', 'r', 'A', 'B'))
        record = observation_ledger.records(c.controller.ledger.read())[oid]
        (frozen, seed) = (record['frozen_input'], record['frozen_input']['evaluator_seed'])
        _write_launch(out, {'schema': LAUNCH_SCHEMA, 'family': 'observation_af2', 'candidate_id': candidate.candidate_id, 'observation_id': oid, 'attempt': 1, 'kind': record['kind'], 'protocol_id': record['protocol_id'], 'input_sha256': frozen['file_sha256'], 'reference_sha256': frozen['reference_sha256'], 'axes_profile': 'canonical_af2_binder_aligned', 'evaluator_seed': seed, 'expected_protocol': PROTOCOL})
        binder = frozen['identity']['chain_sequences']['D']
        metrics = PARENT_L if binder == PARENT_SEQ else CHILD_L
        write_report(out, frozen, seed=seed, metrics=dict(metrics, pLDDT=metrics['pLDDT'] - 0.5 * seed), binder=binder)
        context = ParserContext(target_id='trimer_fixture', runtime_bucket_id='fixture', candidate_id=candidate.candidate_id, parent_ids=[candidate.candidate_id])
        (row,) = parse_af2(out, context)
        slot = WorkerSlot(0, '0', cand=candidate, out_dir=out, launched_at=time.time())
        append_charged_result(c.archive, slot, row, observed_at=time.time())
        c.controller.settle(slot, cumulative_gpu_h=0.002, final=True)
        done.append(oid)
    return done
