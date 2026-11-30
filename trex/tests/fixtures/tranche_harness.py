"""Deterministic multi-worker CPU harness for the sequence-tranche controller.

Qualification tool for the W>=2 step, never a production path: nothing in
``trex`` imports this module. Each scenario runs the *real* ``TrancheController``
and the *real* ``trex.controller`` main loop with two (or more) workers on a
fresh archive. Only the outside world is replaced:

* native generators, the canonical evaluator and evaluator canaries are short
  CPU child processes (``python -c "sleep; exit"``) with scripted timing, exit
  codes and outputs (finals, reported GPU-h, AF2 receipts);
* AF2 receipt verification of L rows is a scripted verdict per attempt
  (``ok`` / ``io`` / ``receipt`` ...), the canary receipt is checked by the real
  ``TrancheController`` code with array verification stubbed;
* the evidence-only state probe (called once per loop iteration) is the scripted
  Supervisor/operator stub: it applies real ``apply_actions`` decisions (route
  pause, campaign stop), ledger observation requests and operator receipts
  (overrun acknowledgement) when a scenario's trigger condition holds.

No GPU, no LLM, no network. ``run_all`` returns a JSON-serializable receipt;
``scripts/run_tranche_harness.py`` writes it to disk. Scenarios:

``queued_lease_starts_at_dispatch`` a reserved member that waits past its nominal lease
                                  while both workers are busy starts later with its
                                  full lease (queue wait does not consume it)
``launch_exception``              a member whose launch raises is released, never retried
``terminal_incomplete_quarantine`` a deterministic L failure is terminal and auto-quarantined
``evaluator_outage_canary``       io failures degrade the evaluator; with no L left an
                                  accounting-only canary restores health
``overrun_ack``                   a measured lease overrun blocks new generation only:
                                  L drains, the next member waits for the operator receipt
``observation_alias``             re-requesting a materialized observation key with a
                                  hypothesis link keeps the loop alive
``restart_outbox_replay``         a controller exit mid-wave resumes without duplicate launches
``stop_drain``                    a campaign stop cancels unstarted work, stops running natives
                                  and drains admitted L before the loop ends
"""
from __future__ import annotations
from trex.schemas import ActionCandidate
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import replace
from pathlib import Path
from ...archive import Archive
from ...af2_observation import file_sha256
from ...identity import RecordRef, digest
from ...output_identity import chain_sequences
from ...schemas import ActionCandidate, ResultRecord, TargetConstraint, to_jsonable
SCHEMA = 'trex.tranche-harness-receipt.v1'
BINDERS = ['TRP', 'HIS', 'LYS', 'ARG', 'GLU', 'ASP', 'PHE', 'MET', 'SER', 'THR', 'ASN', 'GLN']

def write_pdb(path: Path, binder: str='TRP', *, chains=('A', 'B')) -> Path:
    rows = [('A', 1, 'ALA', (0, 0, 0)), ('A', 2, 'GLY', (2, 0, 0)), ('A', 3, 'CYS', (0, 3, 0)), ('B', 1, binder, (0, 0, 4)), ('B', 2, 'TYR', (2, 2, 5))]
    lines = [f'ATOM  {i:5d}  CA  {aa:3s} {c}{r:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C  \n' for (i, (c, r, aa, (x, y, z))) in enumerate(rows, 1) if c in chains]
    path.write_text(''.join(lines) + 'END\n')
    return path

class Patcher:
    """Minimal monkeypatch (attributes and environment) with ordered restore."""

    def __init__(self):
        self._undo = []

    def setattr(self, obj, name, value):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def setenv(self, name, value):
        self._undo.append((os.environ, name, os.environ.get(name)))
        os.environ[name] = value

    def restore(self):
        for (obj, name, value) in reversed(self._undo):
            if obj is os.environ:
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            else:
                setattr(obj, name, value)
        self._undo.clear()

def _candidate(cid, *, cap_gpu_h=0.1, lease_s=600.0, family='fake_generator'):
    return ActionCandidate(candidate_id=cid, parent_result_id=None, method_family=family, config_delta={'resource_lease': {'max_worker_gpu_h': cap_gpu_h, 'lease_expires_at': time.time() + lease_s}}, hypothesis_refs=[])

class Scenario:
    """One harness run: fixture archive, scripted processes/verdicts and a stub."""

    def __init__(self, name, root: Path, *, members, L_verdicts=None, workers=2, config_extra=None, max_iterations=400, stub=None):
        (self.name, self.root) = (name, Path(root))
        self.root.mkdir(parents=True, exist_ok=True)
        self.members = members
        self.L_verdicts = dict(L_verdicts or {})
        (self.workers, self.max_iterations) = (workers, max_iterations)
        self.config_extra = config_extra or {}
        self.stub = stub
        (self.started, self.events, self.wait_states) = ([], [], [])
        self.target_pdb = write_pdb(self.root / 'target.pdb', chains=('A',))
        self.qualification_input = write_pdb(self.root / 'qualification_input.pdb', 'GLY')
        self.archive_root = self.root / 'archive'
        self.target = TargetConstraint('harness_target', 'receptor', chain_ids=['A'])
        mapping = [{'pdb': ['A', n, '', aa], 'canonical': n} for (n, aa) in enumerate(['ALA', 'GLY', 'CYS'], 1)]
        self.wave = [_candidate(cid, cap_gpu_h=spec.get('cap_gpu_h', 0.1), lease_s=spec.get('lease_s', 600.0)) for (cid, spec) in members.items()]
        self.config = {'schema': 'trex.tranche-controller', 'mode': 'fixed_qualification', 'total_gpu_h': 20.0, 'canonical_evaluation_attempt_cap_s': 60, 'target_profile': {'target_id': self.target.target_id, 'target_chains': ['A'], 'scope': 'harness', 'structure_sha256': file_sha256(self.target_pdb), 'sequence_sha256': digest({'A': list(chain_sequences(self.target_pdb)['A'])}), 'residue_mapping': mapping, 'mapping_sha256': digest(mapping)}, 'evaluator_profile': {f'{k}_sha256': digest(k) for k in ['revision', 'weights', 'settings']}, 'fixed_wave': [to_jsonable(c) for c in self.wave], 'evaluator_qualification_report': 'harness-only', **self.config_extra}

    def adapter(self):
        from ...execution.tranche_controller import active
        return active(self._archive) if getattr(self, '_archive', None) is not None else None

    def log(self, event, **detail):
        self.events.append({'t': round(time.time() - self.t0, 3), 'event': event, **detail})

    def _launch(self, candidate, **kwargs):
        from ...execution.dispatch import PermanentDispatchSkip
        cid = candidate.candidate_id
        output = self.archive_root / 'harness_outputs' / cid
        output.mkdir(parents=True, exist_ok=True)
        if cid.startswith('tranche_obs_'):
            self.log('observation_dispatch_unavailable', candidate=cid)
            raise PermanentDispatchSkip('harness: advisory observation worker unavailable')
        if cid.startswith('tranche_canary_'):
            frozen = self.adapter().frozen_parent(candidate)
            (output / 'af2_refilter_result.json').write_text(json.dumps({'execution_input': {'input_sha256': frozen['file_sha256'], 'seed': 0}, 'metric_audit': {'metric_reference_sha256': frozen['reference_sha256']}}))
            spec = {'sleep': 0.2, 'exit': 0}
        elif cid.startswith('tranche_L_'):
            spec = {'sleep': 0.2, 'exit': 0}
        else:
            spec = self.members[cid]
            if spec.get('raise'):
                self.log('launch_raised', candidate=cid)
                raise OSError('harness: executable missing')
        (output / 'harness_spec.json').write_text(json.dumps({'candidate_id': cid, **spec}))
        if spec.get('wait_for_file'):
            argv = [sys.executable, '-c', 'import pathlib,sys,time\npath=pathlib.Path(sys.argv[1]); deadline=time.monotonic()+30\nwhile not path.exists() and time.monotonic()<deadline: time.sleep(.02)\nsys.exit(int(sys.argv[2]) if path.exists() else 124)\n', str(spec['wait_for_file']), str(int(spec.get('exit', 0)))]
        else:
            argv = [sys.executable, '-c', f"import time,sys; time.sleep({float(spec.get('sleep', 0.2))}); sys.exit({int(spec.get('exit', 0))})"]
        proc = subprocess.Popen(argv, start_new_session=True)
        self.started.append({'candidate_id': cid, 'gpu_id': kwargs.get('gpu_id'), 't': round(time.time() - self.t0, 3)})
        # The native launch identity carrier a real launch writes: result processing reads
        # the runtime bucket of the launched method definition from launch.json.
        from ...methods.contracts import write_json
        write_json(output / 'launch.json', {'candidate_id': cid, 'family': candidate.method_family,
                                            'method_definition': {'family': candidate.method_family,
                                                                  'runtime_bucket_id': 'harness'}})
        return (proc, output, str(self.qualification_input), candidate.parent_result_id or '', 'A', 'B')

    def _native_parser(self, output, ctx):
        spec = json.loads((Path(output) / 'harness_spec.json').read_text())
        rows = []
        finals = spec.get('finals', [])
        for (n, binder) in enumerate(finals):
            pdb = write_pdb(Path(output) / f'final_{n}.pdb', binder)
            gpu = spec.get('gpu_h', 0.0) if n == 0 else 0.0
            rows.append(ResultRecord(f"{spec['candidate_id']}_final_{n}", list(ctx.parent_ids), ctx.target_id, 'fake_generator',  {},   gpu, 'ok', {'final_emission_ordinal': str(n)}, {'pdb_path': str(pdb)}))
        if not finals and spec.get('gpu_h'):
            rows.append(ResultRecord(f"{spec['candidate_id']}_no_final", list(ctx.parent_ids), ctx.target_id, 'fake_generator',  {},   spec['gpu_h'], 'no_artifacts', {'accounting_only': '1'}, {}))
        return rows

    def _af2_parser(self, output, ctx):
        cid = next(iter(ctx.parent_ids))
        return [ResultRecord(f'L_{cid}', list(ctx.parent_ids), ctx.target_id, 'structure_refilter',  {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 0.5},   0.0, 'ok', {'evaluation_status': 'complete', 'canonical_evaluation_class': 'strict'}, {'pdb_path': str(self.qualification_input)})]

    def _verified_evaluation(self, controller, candidate, output_dir):
        from ...execution.tranche_controller import EvaluationFailure
        state = controller.ledger.read()
        obligation = state['obligations'][candidate.config_delta['tranche_obligation_id']]
        source = next((r for r in controller.archive.iter_records(ResultRecord) if r.result_id == obligation['source_ref']['local_id']))
        binder = Path(source.artifacts['pdb_path']).read_text().split('\n')[3][17:20]
        attempt = candidate.config_delta['attempt']
        plan = self.L_verdicts.get(binder, ['ok'])
        verdict = plan[min(attempt, len(plan)) - 1]
        if verdict != 'ok':
            self.log('L_verdict', binder=binder, attempt=attempt, verdict=verdict)
            raise EvaluationFailure(verdict, f'harness verdict {verdict}')
        return (digest(candidate.candidate_id), {'plddt': 0.95, 'i_pae': 0.1, 'binder_scrmsd_ca': 0.5})

    def _probe(self, *args, **kwargs):
        assert kwargs.get('evidence_only'), 'fixed-wave harness never calls adaptive planning'
        return {'evidence': {'state_label': 'low_evidence', 'n_all_results': 0, 'run_su_count': 0}}

    def _checkpoint(self, *args, **kwargs):
        from ...execution.progress_checkpoint import ProgressCheckpointResult
        if self.stub is not None and self.adapter() is not None:
            self.stub(self)
        return ProgressCheckpointResult(last_checkpoint_at=0.0, latest_state=None, wrote_checkpoint=False)

    def run(self, *, max_iterations=None):
        from ... import controller
        from ...campaign.runtime import ControllerLoopConfig, RuntimePaths
        from ...execution import tranche_controller as tc
        self.t0 = getattr(self, 't0', time.time())
        patch = Patcher()
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(self.config))
        target_path = self.root / 'target.json'
        target_path.write_text(json.dumps(to_jsonable(self.target)))
        scenario = self
        try:
            patch.setenv('TREX_EVALUATION_POLICY', 'sequence_evaluation_batches')
            patch.setenv('TREX_TRANCHE_CONFIG', str(config_path))
            patch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
            # Native generator: the test-only fake generator plugin (TREX_BACKEND_PLUGINS).
            from . import fake_generator_plugin
            from ...backend_extensions import clear_backend_adapter_cache
            plugins = [item for item in os.environ.get('TREX_BACKEND_PLUGINS', '').split(',') if item.strip()]
            patch.setenv('TREX_BACKEND_PLUGINS', ','.join(plugins + [fake_generator_plugin.SPEC]))
            clear_backend_adapter_cache()

            def qualify(self_, path):
                frozen = self_._freeze(scenario.qualification_input)
                self_.qualification_canary_input = {'path': str(frozen), 'file_sha256': file_sha256(frozen), 'reference_path': str(frozen), 'reference_sha256': file_sha256(frozen), 'qualification_receipt_sha256': digest('harness')}
                self_.ledger.qualify_evaluator(receipt_sha256=digest('harness'), healthy=True)
                scenario._archive = self_.archive
            patch.setattr(tc.TrancheController, 'qualify_evaluator', qualify)
            patch.setattr(tc.TrancheController, '_verified_evaluation', lambda self_, candidate, output: scenario._verified_evaluation(self_, candidate, output))
            patch.setattr(tc.TrancheController, '_verify_evaluator', lambda self_, report: None)
            patch.setattr(tc, 'verify_observation', lambda report, directory: {})
            patch.setattr(controller, '_require_foldseek_available', lambda *a, **kw: '/harness/foldseek')
            patch.setattr(controller, '_require_p2_runtime_available', lambda **kw: 'harness')
            patch.setattr(controller, 'refresh_progress_checkpoint', self._checkpoint)
            patch.setattr(controller, 'run_live_tick', self._probe)
            patch.setattr(controller, '_dispatch_candidate_unchecked', self._launch)
            patch.setattr(fake_generator_plugin, 'parse_records', self._native_parser)
            patch.setattr(controller, 'parse_af2_refilter_output', self._af2_parser)
            argv = ['--archive-root', str(self.archive_root), '--target-constraint', str(target_path), '--target-pdb', str(self.target_pdb), '--enabled-families', 'fake_generator,structure_refilter', '--worker-gpus', ','.join((str(i) for i in range(self.workers))), '--max-wall-h', '1', '--llm-model', 'claude-cli/claude-opus-5']
            loop = ControllerLoopConfig(maximum_iterations=max_iterations or self.max_iterations, poll_interval_seconds=0.05, state_probe_cache_seconds=0.0)
            controller.main(argv, runtime_paths=RuntimePaths.from_environment({}, default_repo_root=self.root), loop_config=loop)
        finally:
            patch.restore()
        return self

    def summary(self):
        from ...execution.scheduler_accounting import read_observations
        from ...execution.tranches import TrancheLedger
        ledger = TrancheLedger(self.archive_root)
        summary = ledger.summary()
        state = ledger.read()
        wait = self.archive_root / 'tranche_wait_state.json'
        scheduler = read_observations(self.archive_root)
        return {'barrier': summary['barrier'], 'spent_gpu_h': summary['spent_gpu_h'], 'reserved_gpu_h': summary['reserved_gpu_h'], 'evaluator': summary['evaluator'], 'lease_overruns': summary['lease_overruns'], 'batches': {b: {**{k: v.get(k) for k in ('dispatch_state', 'batch_sealed', 'eligible_final_rows', 'valid_canonical_evaluation_complete', 'incomplete', 'release')}, 'charged_gpu_h': state['batches'][b]['charged_gpu_h']} for (b, v) in summary['batches'].items()}, 'obligations': {oid: {'status': o['status'], 'attempts': len(o['attempts']), 'failure_class': o.get('failure_class'), 'quarantined': o['quarantined']} for (oid, o) in state['obligations'].items()}, 'advisory_observations': {oid: {'status': o['status'], 'aliases': len(o['aliases']), 'requests': len(o['requests'])} for (oid, o) in state.get('advisory_observations', {}).items()}, 'events_logged': len(ledger.events()), 'revision': state['revision'], 'wait_state_file': json.loads(wait.read_text()) if wait.exists() else None, 'scheduler_idle_by_cause_gpu_h': scheduler.get('idle_by_cause_gpu_h'), 'scheduler_segment_breaks': scheduler.get('segment_breaks', []), 'launches': list(self.started), 'events': list(self.events)}

def _decide(scenario, actions, decision_id):
    """Real apply_actions on a real projection, with the campaign goal profile set for the call only."""
    from ...execution import campaign_runtime as runtime
    from ...execution.control_actions import apply_actions
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    adapter = scenario.adapter()
    patch = Patcher()
    try:
        patch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
        cap = {'executable': True, 'requires_parent_pdb': False, 'operator_id': 'fake_generator_default', 'lane_id': 'generation', 'resource_class': 'standard', 'runtime_bucket_id': 'harness', 'native_parameters': {}, 'output_bound_semantics': {}}
        patch.setattr(runtime, 'capabilities', lambda adapter_: {'fake_generator': cap})
        adapter.config.setdefault('campaign', {})
        evidence = replace(_empty_evidence(), target_id=adapter.target.target_id, tick_id=decision_id)
        context = runtime.project(adapter, evidence, slots=0)
        body = []
        for (verb, kind, local) in actions:
            body.append({'request_id': f'{verb}:{local}:{decision_id}', 'action': verb, 'snapshot_id': context['snapshot_id'], 'subject_ref': {'archive_id': context['archive_id'], 'kind': kind, 'local_id': local}, 'reason_refs': [context['summary_ref']], 'reason': 'harness scripted decision', 'expected_information': 'liveness'})
        return apply_actions(adapter, context, body, [], decision_id=decision_id)
    finally:
        patch.restore()

def _once(scenario, key, condition, effect):
    done = scenario.__dict__.setdefault('_done', set())
    if key not in done and condition():
        done.add(key)
        effect()

def _state(scenario):
    return scenario.adapter().ledger.read()

def stub_stop(scenario):

    def condition():
        batches = _state(scenario)['batches']
        return batches['g1']['dispatch_state'] == 'claimed' and batches['g3']['dispatch_state'] == 'reserved'

    def effect():
        result = _decide(scenario, [('stop', 'campaign', scenario.target.target_id)], 'harness_stop')
        scenario.log('campaign_stopped', response=result.responses)
    _once(scenario, 'stop', condition, effect)

def stub_overrun_ack(scenario):
    state = _state(scenario)

    def condition():
        overruns = state.get('lease_overruns') or {}
        L = list(state['obligations'].values())
        return overruns and L and all((o['status'] == 'complete' for o in L)) and (state['batches']['g3']['dispatch_state'] == 'reserved')

    def effect():
        scenario.log('overrun_ack_before', g3=state['batches']['g3']['dispatch_state'], L_complete=sum((o['status'] == 'complete' for o in state['obligations'].values())))
        keys = sorted(state['lease_overruns'])
        scenario.adapter().ledger.acknowledge_overrun(keys=keys, evidence_sha256=digest(['harness_ack', keys]), request_id='harness_operator_ack')
        scenario.log('overrun_acknowledged', keys=keys)
    _once(scenario, 'ack', condition, effect)

def stub_observation_alias(scenario):
    from ...candidate_hypotheses import hypothesis_ref
    from ...observations import ledger as observation_ledger
    from ...schemas import HypothesisCard
    adapter = scenario.adapter()
    # The later requester is an actual archived card; its request carries the card's exact ref.
    card = next((h for h in adapter.archive.iter_records(HypothesisCard) if h.hypothesis_id == 'card_42'), None)
    if card is None:
        card = HypothesisCard(hypothesis_id='card_42', tick_created=0, evidence_refs=[],
                              description='The existing observation is requested by a later alias.', proposals=[])
        adapter.archive.append(card)
    source = hypothesis_ref(card, archive_id=adapter.origin).to_dict()
    state = _state(scenario)
    rows = state['batches']['g1']['final_rows']
    if not rows:
        return
    row = rows[0]
    frozen = {k: row['frozen_input'][k] for k in ('path', 'file_sha256', 'reference_path', 'reference_sha256')}
    frozen['source_ref'] = row['source_ref']

    def request(hypothesis_id):

        def apply(st):
            observation_ledger.add(st, request_key=digest(['harness_observation', row['request_key']]), kind='mouse_refold', protocol_id='harness_mouse_v1', protocol_spec_sha256=digest('harness_protocol'), molecule_key=row['molecule_key'], batch_id='g1', input_ref=row['source_ref'], frozen=frozen, request_identity={'harness': row['request_key']}, execution_family='observation_af2', attempt_cap_gpu_h=0.01, max_attempts=2, barrier_contract='advisory_non_blocking', alias=digest(['alias', hypothesis_id]), request={'request_id': f'q:{hypothesis_id}', **({'hypothesis_id': hypothesis_id} if hypothesis_id else {}), **({'hypothesis_ref': source} if hypothesis_id == card.hypothesis_id else {})})
        adapter.ledger._mutate('harness_observation_request', {'hypothesis_id': hypothesis_id}, apply)
    busy = all((state['batches'][b]['dispatch_state'] == 'claimed' and (not state['batches'][b]['batch_sealed']) for b in ('g2', 'g3')))
    _once(scenario, 'request', lambda : busy, lambda : (request(None), scenario.log('observation_requested')))
    records = state.get('advisory_observations', {})
    materialized = any((c.candidate_id.startswith('tranche_obs_') for c in adapter.archive.iter_records(ActionCandidate)))
    queued = any((r['status'] == 'queued' for r in records.values()))

    def alias_after_materialization():
        request('card_42')
        scenario.log('observation_re_requested_with_hypothesis', observation_status='queued_and_materialized')
        (scenario.root / 'alias_registered').touch()
    _once(scenario, 'alias', lambda : materialized and queued, alias_after_materialization)

def _check(results, name, ok, detail=''):
    results.append({'check': name, 'pass': bool(ok), **({'detail': detail} if detail else {})})

def scenario_queued_lease(root):
    s = Scenario('queued_lease_starts_at_dispatch', root, members={'g1': {'sleep': 3.5, 'finals': ['TRP']}, 'g2': {'sleep': 3.5, 'finals': ['HIS']}, 'g3': {'sleep': 0.2, 'finals': ['LYS'], 'lease_s': 3.0, 'cap_gpu_h': 0.001}}).run()
    (out, checks) = (s.summary(), [])
    from ...execution.tranches import TrancheLedger
    g3 = TrancheLedger(s.archive_root).read()['batches']['g3']
    _check(checks, 'queued member kept past its nominal lease', out['batches']['g3'].get('release') is None, out['batches']['g3'])
    _check(checks, 'queued member launched once after the wait', sum((x['candidate_id'] == 'g3' for x in out['launches'])) == 1)
    _check(checks, 'lease moved by the queue wait', (g3.get('lease_queue_shift_s') or 0) >= 3.0, g3.get('lease_queue_shift_s'))
    _check(checks, 'all drained, barrier clear, nothing reserved', not out['barrier']['blocks_planning'] and out['reserved_gpu_h'] == 0 and all((o['status'] == 'complete' for o in out['obligations'].values())) and (len(out['obligations']) == 3))
    return (s, out, checks)

def scenario_launch_exception(root):
    s = Scenario('launch_exception', root, members={'g1': {'sleep': 0.3, 'finals': ['TRP']}, 'g2': {'raise': True}}).run()
    (out, checks) = (s.summary(), [])
    release = out['batches']['g2'].get('release') or {}
    _check(checks, 'raised launch released without retry', out['batches']['g2']['dispatch_state'] == 'released_unstarted' and release.get('process_absence') == 'unverified_launch_raised_without_handle', release)
    _check(checks, 'raised member launched zero times', all((x['candidate_id'] != 'g2' for x in out['launches'])))
    _check(checks, 'barrier drains', not out['barrier']['blocks_planning'] and out['reserved_gpu_h'] == 0)
    return (s, out, checks)

def scenario_terminal_incomplete(root):
    s = Scenario('terminal_incomplete_quarantine', root, L_verdicts={'TRP': ['receipt']}, members={'g1': {'sleep': 0.3, 'finals': ['TRP', 'HIS']}}).run()
    (out, checks) = (s.summary(), [])
    bad = [o for o in out['obligations'].values() if o['failure_class'] == 'receipt']
    _check(checks, 'receipt failure terminal after one attempt and auto-quarantined', len(bad) == 1 and bad[0]['status'] == 'incomplete' and (bad[0]['attempts'] == 1) and bad[0]['quarantined'], bad)
    _check(checks, 'evaluator stays healthy (not evaluator-wide)', out['evaluator']['health'] == 'healthy')
    _check(checks, 'barrier drains', not out['barrier']['blocks_planning'])
    return (s, out, checks)

def scenario_outage_canary(root):
    s = Scenario('evaluator_outage_canary', root, L_verdicts={'TRP': ['io', 'io']}, members={'g1': {'sleep': 0.3, 'finals': ['TRP']}, 'g2': {'sleep': 0.3, 'finals': []}}).run()
    (out, checks) = (s.summary(), [])
    canaries = out['evaluator']['canaries']
    _check(checks, 'io failures retried once then terminal', [o['attempts'] for o in out['obligations'].values()] == [2], out['obligations'])
    _check(checks, 'one canary ran and succeeded', len(canaries) == 1 and next(iter(canaries.values()))['status'] == 'succeeded', canaries)
    _check(checks, 'health restored by the canary', out['evaluator']['health'] == 'healthy' and (out['evaluator']['degraded'] or {}).get('recovered_by', {}).get('kind') == 'evaluator_canary', out['evaluator']['degraded'])
    _check(checks, 'terminal incomplete quarantined after recovery; barrier drains', all((o['quarantined'] for o in out['obligations'].values() if o['status'] == 'incomplete')) and (not out['barrier']['blocks_planning']))
    _check(checks, 'canary launched once', sum((x['candidate_id'].startswith('tranche_canary_') for x in out['launches'])) == 1)
    return (s, out, checks)

def scenario_overrun(root):
    s = Scenario('overrun_ack', root, stub=stub_overrun_ack, config_extra={'lease_overrun_policy': 'operator_acknowledgement'}, members={'g1': {'sleep': 0.5, 'finals': ['TRP'], 'cap_gpu_h': 1e-06}, 'g2': {'sleep': 0.3, 'finals': ['HIS']}, 'g3': {'sleep': 0.3, 'finals': ['LYS']}}).run()
    (out, checks) = (s.summary(), [])
    ack = next((e for e in out['events'] if e['event'] == 'overrun_ack_before'), None)
    _check(checks, 'overrun recorded per lease (no global latch)', 'native:g1' in out['lease_overruns'] and out['lease_overruns']['native:g1']['acknowledged'], out['lease_overruns'])
    _check(checks, 'L drained and next member held until the operator receipt', ack is not None and ack['g3'] == 'reserved' and (ack['L_complete'] >= 2), ack)
    _check(checks, 'after acknowledgement the held member ran and drained', out['batches']['g3']['valid_canonical_evaluation_complete'] == 1 and (not out['barrier']['blocks_planning']))
    overrun = out['lease_overruns'].get('native:g1') or {}
    _check(checks, 'measured overrun stays charged', (overrun.get('charged') or 0) > 1e-06, overrun)
    return (s, out, checks)

def scenario_observation_alias(root):
    release = str(Path(root) / 'alias_registered')
    s = Scenario('observation_alias', root, stub=stub_observation_alias, members={'g1': {'sleep': 0.3, 'finals': ['TRP']}, 'g2': {'wait_for_file': release}, 'g3': {'wait_for_file': release}}).run()
    (out, checks) = (s.summary(), [])
    record = next(iter(out['advisory_observations'].values()), {})
    _check(checks, 'alias re-request after materialization kept the loop alive', any((e['event'] == 'observation_re_requested_with_hypothesis' for e in out['events'])), out['events'])
    _check(checks, 'one observation record with two aliases/requests', record.get('aliases') == 2 and record.get('requests') == 2, record)
    _check(checks, 'observation settled terminal; barrier drains', record.get('status') == 'incomplete' and (not out['barrier']['blocks_planning']), record)
    return (s, out, checks)

def scenario_restart(root):
    s = Scenario('restart_outbox_replay', root, members={'g1': {'sleep': 1.0, 'finals': ['TRP']}, 'g2': {'sleep': 1.0, 'finals': ['HIS']}, 'g3': {'sleep': 0.2, 'finals': ['LYS']}})
    s.run(max_iterations=1)
    first = s.summary()
    s.run()
    (out, checks) = (s.summary(), [])
    counts = {}
    for launch in out['launches']:
        counts[launch['candidate_id']] = counts.get(launch['candidate_id'], 0) + 1
    _check(checks, 'first run stopped mid-wave', first['batches']['g3']['dispatch_state'] in {'reserved', 'claimed'} or any((not b['batch_sealed'] for b in first['batches'].values())), first['batches'])
    _check(checks, 'no candidate launched twice across the restart', all((v == 1 for v in counts.values())), counts)
    _check(checks, 'every member and L completed exactly once', all((out['batches'][b]['valid_canonical_evaluation_complete'] == 1 for b in ('g1', 'g2', 'g3'))) and (not out['barrier']['blocks_planning']))
    return (s, out, checks)

def scenario_stop(root):
    native_duration = 5.0
    s = Scenario('stop_drain', root, stub=stub_stop, members={'g1': {'sleep': native_duration, 'finals': ['TRP']}, 'g2': {'sleep': native_duration, 'finals': ['HIS']}, 'g3': {'sleep': 0.2, 'finals': ['LYS']}}).run()
    (out, checks) = (s.summary(), [])
    _check(checks, 'unstarted member cancelled by the stop', out['batches']['g3']['dispatch_state'] == 'cancelled', out['batches']['g3'])
    _check(checks, 'cancelled member never launched', all((x['candidate_id'] != 'g3' for x in out['launches'])))
    _check(checks, f'running natives stopped before their scripted end ({native_duration:g} s)', all((out['batches'][b]['charged_gpu_h'] < native_duration / 3600 for b in ('g1', 'g2'))), {b: out['batches'][b]['charged_gpu_h'] for b in ('g1', 'g2')})
    _check(checks, 'admitted L drained before the loop ended', all((o['status'] in {'complete', 'incomplete'} for o in out['obligations'].values())) and (not out['barrier']['blocks_planning']))
    return (s, out, checks)
SCENARIOS = {'queued_lease_starts_at_dispatch': scenario_queued_lease, 'launch_exception': scenario_launch_exception,'terminal_incomplete_quarantine': scenario_terminal_incomplete, 'evaluator_outage_canary': scenario_outage_canary, 'overrun_ack': scenario_overrun, 'observation_alias': scenario_observation_alias, 'restart_outbox_replay': scenario_restart, 'stop_drain': scenario_stop}

def run_one(name, workdir: Path) -> dict:
    started = time.time()
    try:
        (_, summary, checks) = SCENARIOS[name](Path(workdir) / name)
        error = None
    except Exception as exc:
        (summary, checks) = (None, [])
        error = f'{type(exc).__name__}: {exc}\n{traceback.format_exc()[-4000:]}'
    return {'scenario': name, 'passed': error is None and bool(checks) and all((c['pass'] for c in checks)), 'checks': checks, 'error': error, 'wall_s': round(time.time() - started, 2), 'summary': summary}

def run_all(workdir: Path | None=None, names=None) -> dict:
    workdir = Path(workdir or tempfile.mkdtemp(prefix='tranche_harness_'))
    names = list(names or SCENARIOS)
    results = [run_one(name, workdir) for name in names]
    receipt = {'schema': SCHEMA, 'workdir': str(workdir), 'workers': 2, 'python': sys.executable, 'host': os.uname().nodename, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'created_at': time.time(), 'scenarios': results, 'passed': all((r['passed'] for r in results)), 'scope': 'CPU-only controller liveness/accounting qualification with fake workers; no GPU, native method, AF2 or LLM is exercised'}
    receipt['receipt_sha256'] = digest({k: v for (k, v) in receipt.items() if k != 'created_at'})
    return receipt
