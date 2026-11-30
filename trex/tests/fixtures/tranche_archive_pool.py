"""A minimal synthetic tranche archive pool (ledger/row joins, Proton paired block) for CPU tests."""

from trex.schemas import ActionCandidate
import hashlib
import json
import random
import uuid
from pathlib import Path
from trex.archive import Archive
from trex.evaluation_policy import resolve, record_binding
from trex.execution.tranches import TrancheLedger, _obligation_frozen, _encode
from trex.identity import RecordRef, digest, molecule_key
from trex.schemas import ActionCandidate, ResultRecord, to_jsonable


MAPPING = [{'pdb': [c, i, '', 'ALA'], 'canonical': 80 + i, 'mature': i} for c in 'ABC' for i in range(1, 4)]


TARGET = {'target_id': 'TRIMER_FIXTURE_TARGET', 'target_chains': ['A', 'B', 'C'], 'scope': 'TRIMER_FIXTURE_SCOPE', 'structure_sha256': digest('trimer-structure'), 'sequence_sha256': digest('trimer'), 'residue_mapping': MAPPING, 'mapping_sha256': digest(MAPPING)}


EVALUATOR = {f'{k}_sha256': digest(k) for k in ('revision', 'weights', 'settings')}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sequence(i, length=60):
    rng = random.Random(f'seq{i}')
    return ''.join((rng.choice('ACDEFGHIKLMNPQRSTVWY') for _ in range(length)))


class Campaign:
    """Minimal tranche archive with exact ledger/row joins (no GPU artifacts)."""

    def __init__(self, root, *, target=TARGET, evaluator=EVALUATOR, observation_profile='canonical_af2_binder_aligned'):
        self.root = Path(root)
        self.observation_profile = observation_profile
        self.evaluation_policy = resolve(observation_profile)
        self.root.mkdir(parents=True)
        self.archive_id = str(uuid.uuid4())
        (self.root / 'archive_identity.json').write_text(json.dumps({'schema': 'trex.archive-identity.v1', 'archive_id': self.archive_id}))
        self.archive = Archive(self.root)
        self.config = {'schema': 'trex.tranche-controller', 'mode': 'campaign_production', 'observation_profile': observation_profile, 'target_profile': target, 'evaluator_profile': evaluator, 'resolved_evaluation_policy': self.evaluation_policy.document()}
        self.ledger = TrancheLedger(self.root).initialize(total_gpu_h=100.,L_cap_gpu_h=.1,target_profile_sha256=digest(target),evaluator_profile_sha256=digest(evaluator), evaluation_policy_sha256=self.evaluation_policy.document()['sha256'])
        self.counter = 0
        self.L_rows = {}
        self.files = self.root.parent / f'{self.root.name}_files'
        self.files.mkdir()

    def ref(self, record):
        return RecordRef(self.archive_id, 'result', record.result_id, digest(to_jsonable(record))).to_dict()

    def _file(self, name, content):
        path = self.files / name
        path.write_text(content)
        return path

    def _candidate(self, family, parent_result_id=None):
        self.counter += 1
        cid = f'cand_{self.counter}'
        self.archive.append(ActionCandidate(candidate_id=cid, parent_result_id=parent_result_id, method_family=family, config_delta={}, hypothesis_refs=[]))
        return cid

    def _row(self, family, parent_ids, bins, artifacts=None):
        self.counter += 1
        record = ResultRecord(result_id=f'{family}_{self.counter}', parent_ids=parent_ids, target_id='trimer', method_family=family,  metrics={},   gpu_h=0.1, exit_status='ok', bins=bins, artifacts=artifacts or {})
        self.archive.append(record)
        return record

    def generator(self, seq, family='rfdiffusion3', *, launched=True, consumed_parent=None):
        parent_ids = [self._candidate(family, consumed_parent)] if launched else ['unlogged_launch']
        return self._row(family, parent_ids, {'binder_sequence': seq})

    def redesign(self, seq, parent):
        return self._row('proteinmpnn_redesign', [self._candidate('proteinmpnn_redesign', parent.result_id)], {'binder_sequence': seq})

    def proton(self, seq, root, *, group, design_key, lam=None, seed=None, registration=None):
        """Proton row; with ``lam`` it is a complete native arm as ``trex.proton.adapter``
        archives it (receipt and parent registration bound by hash)."""
        root_ref = self.ref(root)
        bins = {'binder_sequence': seq, 'root_ref': json.dumps(root_ref, sort_keys=True), 'origin_parent_key': digest(root_ref), 'comparison_group_id': group, 'proton_design_key': design_key}
        artifacts = {}
        if lam is not None:
            receipt = self._file(f'proton_receipt_{design_key[:10]}.json', json.dumps({'design_key': design_key, 'comparison_group_id': group, 'lambda': lam, 'solver_seed': seed, 'status': 'complete', 'molecule_key': molecule_key(seq), 'canonical_sequence': seq}))
            bins.update(proton_lambda=str(lam), proton_solver_seed=str(seed), proton_arm_status='complete')
            artifacts = {'proton_receipt': str(receipt), 'proton_receipt_sha256': sha(receipt), 'parent_registration': str(registration), 'parent_registration_sha256': sha(registration)}
        return self._row('proton_pottsmpnn_redesign', [self._candidate('proton_pottsmpnn_redesign', root.result_id)], bins, artifacts)

    def register_proton_parent(self, root, root_seq, *, group):
        """The registry files ``calibration.resolve_control_arm`` reads: the hash-bound
        parent registration (outside the archive) and the group's registered plan."""
        frozen = self.ledger['obligations'][self.ledger['claims'][molecule_key(root_seq)]]['frozen_input']
        payload = {'identity': {'molecule_key': molecule_key(root_seq)}, 'frozen_parent': {'sha256': frozen['file_sha256']}, 'root_ref': self.ref(root), 'origin_parent_key': digest(self.ref(root))}
        registration = {**payload, 'registration_id': digest(payload)}
        path = self._file(f"registration_{registration['registration_id'][:10]}.json", json.dumps(registration))
        plans = self.root / 'proton_registry' / 'plans'
        plans.mkdir(parents=True, exist_ok=True)
        (plans / f'{group}.json').write_text(json.dumps({'comparison_group_id': group, 'parent_id': registration['registration_id']}))
        return path

    def offer(self, source, seq, *, status='complete', metrics=None, selection='primary_selected', batch='b1', canonical_evaluation_class=None):
        mk = molecule_key(seq)
        row = {'source_ref': self.ref(source), 'molecule_key': mk, 'selection': selection, 'ordinal': 0}
        entry = self.ledger['batches'].setdefault(batch, {'final_rows': [], 'invalid_finals': {}, 'dispatch_state': 'closed', 'batch_sealed':True, 'cap_gpu_h':0.,'charged_gpu_h':0.})
        if selection == 'not_selected':
            entry['final_rows'].append(row)
            return mk
        oid = digest([self.archive_id, mk])
        design = self._file(f'design_{oid[:10]}.pdb', f'design {seq}\n')
        reference = self._file(f'reference_{oid[:10]}.pdb', f'reference {seq}\n')
        obligation = {'obligation_id': oid, 'molecule_key': mk, 'source_ref': row['source_ref'], 'status': status, 'canonical_primary': True, 'evaluation_key': None, 'receipt_ref': None, 'failure_reason': 'fixture failure' if status == 'incomplete' else None, 'quarantined': False, 'frozen_input': {'path': str(design), 'file_sha256': sha(design), 'reference_path': str(reference), 'reference_sha256': sha(reference)}}
        if status == 'complete':
            m = {'pLDDT': 85.0, 'iPAE': 0.3, 'RMSD_A': 2.0, 'ipTM': 0.6, **(metrics or {})}
            strict = m['pLDDT'] >= 90 and m['iPAE'] <= 7 / 31 and (m['RMSD_A'] < 1.5)
            report = self._file(f'report_{oid[:10]}.json', json.dumps({'fixture': oid}))
            prediction = self._file(f'prediction_{oid[:10]}.pdb', f'prediction {seq}\n')
            key = digest(['evaluation', oid])
            self.counter += 1
            L = ResultRecord(result_id=f'L_{self.counter}', parent_ids=[f'tranche_L_{oid}'], target_id='trimer', method_family='structure_refilter',  metrics={'pLDDT': m['pLDDT'], 'iPAE': m['iPAE'], 'binder_scRMSD': m['RMSD_A'], 'iptm': m['ipTM']},   gpu_h=0.01, exit_status='ok', bins={'observation_profile': self.observation_profile, 'evaluation_status': 'complete', 'canonical_primary': 'true', 'evaluation_key': key, 'molecule_key': mk, 'canonical_evaluation_class': canonical_evaluation_class or ('strict' if strict else 'valid_nonstrict'), 'archive_id': self.archive_id, **record_binding(self.evaluation_policy)}, artifacts={'af2_report_path': str(report), 'af2_report_sha256': sha(report), 'pdb_path': str(prediction), 'pdb_sha256': sha(prediction)})
            self.archive.append(L)
            self.L_rows[mk] = L
            obligation.update(evaluation_key=key, receipt_ref=self.ref(L))
        row['frozen_input'] = dict(obligation['frozen_input'])
        obligation['frozen_input'] = _obligation_frozen(row['frozen_input'])
        obligation.update(batch_id=batch,reserved_gpu_h=0.,charged_gpu_h=0.)
        self.ledger['obligations'][oid] = obligation
        self.ledger['claims'][mk] = oid
        row['obligation_id'] = oid
        entry['final_rows'].append(row)
        return mk

    def save(self):
        (self.root / 'tranche_controller_config.json').write_text(json.dumps(self.config, indent=1))
        (self.root / 'sequence_tranches.json').write_text(_encode(self.ledger))
        return self.root
