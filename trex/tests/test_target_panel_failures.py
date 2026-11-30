"""Failed comparison states retain causes, partial evidence and retry semantics."""
import copy
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


from trex.observations import target_panel, protenix, protocols, ingest, memory
from trex.observations.backends import _sha
from trex.tests.fixtures.protenix_target_panel import frozen_case, predictions, record


def failed_panel(tmp_path, monkeypatch, errors):
    frozen = frozen_case(tmp_path, monkeypatch)
    native = predictions(tmp_path, frozen)
    samples = json.loads(native.artifacts['samples'])
    output = tmp_path / 'worker' / 'observation'
    output.mkdir(parents=True)
    log = output.parent / 'worker.log'
    log.write_text('')
    launch = {'frozen': frozen, 'protocol_id': target_panel.PID,
              'protocol_spec_sha256': protocols.spec_sha256(target_panel.PID),
              'observation_id': 'fixture', 'kind': 'complex_prediction', 'attempt': 1}
    path = output / 'observation_launch.json'
    path.write_text(json.dumps(launch))

    def native_run(child):
        sid = child.parent.name
        if sid in errors:
            error = errors[sid]
            if error in ('oom', 'malformed_command'):
                argv = ['python', 'inference.py', '--model_name', frozen['sample_models'][0], '--seeds', '101']
                stem = frozen['sample_models'][0] + '_101'
                (child.parent / (stem + '_command.json')).write_text(
                    'incomplete json' if error == 'malformed_command' else json.dumps({'argv': argv}))
                (child.parent / (stem + '.log')).write_text(
                    'torch.OutOfMemoryError: CUDA out of memory\n')
                raise subprocess.CalledProcessError(1, argv)
            raise error
        selected = [s for s in samples if s['target_state'] == sid]
        for sample in selected:
            for name in sample['files']:
                shutil.copy2(Path(native.artifacts['output_dir']) / name, child.parent / name)
        (child.parent / 'protenix_completed.json').write_text(json.dumps({
            'launch_sha256': _sha(child),
            'samples': [{k: v for k, v in s.items() if k != 'target_state'} for s in selected]}))

    target_panel.run_panel(path, launch, native_run)
    monkeypatch.setattr(protenix, '_read_launch', lambda *args: launch)
    context = SimpleNamespace(parent_ids=['candidate'], target_id='synthetic', runtime_bucket_id='rb', tick_id='test')
    row = protenix.parse(output, context)[0]
    rec = record(frozen)
    rec.update(attempts=[{'token': 'token', 'status': 'running', 'charged_gpu_h': 0}],
               status='running', attempt_cap_gpu_h=1., reserved_gpu_h=2., max_attempts=2,
               receipt=None, queued_at=0., evaluation_keys=[], execution_family='observation_protenix',
               barrier_contract='advisory_non_blocking', failure_reason=None, failure_class=None)

    state = {'advisory_observations': {'fixture': rec}, 'spent_gpu_h': 0.,
             'L_cap_gpu_h': 1., 'total_gpu_h': 10., 'batches': {}, 'rounds': {}, 'obligations': {}}

    class Ledger:
        def read(self): return copy.deepcopy(state)
        def _mutate(self, event, payload, fn): return fn(state)

    rows = []
    adapter = SimpleNamespace(ledger=Ledger(), origin='00000000-0000-4000-8000-000000000001',
                              archive=SimpleNamespace(root=tmp_path / 'archive', iter_records=lambda cls: rows))
    candidate = SimpleNamespace(candidate_id='candidate', method_family='observation_protenix',
                                config_delta={'observation_id': 'fixture', 'attempt': 1})
    rows.append(ingest.annotate(adapter, row, candidate, output))
    slot = SimpleNamespace(cand=candidate, proc=SimpleNamespace(returncode=0, _trex_worker_log_path=str(log)),
                           out_dir=output, interruption_reason='')
    return adapter, state, rec, slot, row, context


@pytest.mark.parametrize('error,expected,retry', [
    (ValueError('physical chain sequence differs'), 'input_invalid', False),
    (KeyError('missing native confidence field'), 'receipt', False),
    (OSError('temporary filesystem failure'), 'io', True),
    ('oom', 'oom', True),
])
def test_failure_survives_worker_parser_settlement_and_both_role_views(tmp_path, monkeypatch, error, expected, retry):
    adapter, state, rec, slot, _, _ = failed_panel(tmp_path, monkeypatch, {'wt': error})
    ingest.settle(adapter, slot, cumulative_gpu_h=.1, final=True)
    assert rec['failure_class'] == expected
    assert rec['status'] == ('queued' if retry else 'incomplete')
    body = memory.receipt_body(rec)
    assert body['aggregate']['complete_samples'] == 10
    assert body['state_failures']['wt']['failure_class'] == expected
    _, view = ingest.context_entries(adapter, state)
    from trex.decision_context import core_view
    for supervisor in (False, True):
        packed = core_view({'advisory_observations': view}, supervisor=supervisor)
        assert packed['advisory_observations']['items'][0]['state_failures']['wt']['failure_class'] == expected
    detailed = memory._r_view(rec, body, {})
    assert memory.row_view({'kind': 'complex_prediction', 'complex_prediction': detailed})['state_failures'] == body['state_failures']
    ingest.settle(adapter, slot, cumulative_gpu_h=.1, final=True)
    assert state['spent_gpu_h'] == .1


def test_terminal_state_failure_is_not_retried_with_other_transient_states(tmp_path, monkeypatch):
    adapter, state, rec, slot, _, _ = failed_panel(tmp_path, monkeypatch, {
        'wt': OSError('temporary read failure'), 'peptidefree': ValueError('chain identity differs')})
    ingest.settle(adapter, slot, cumulative_gpu_h=.1, final=True)
    assert rec['failure_class'] == 'input_invalid' and rec['status'] == 'incomplete'
    assert memory.receipt_body(rec)['aggregate']['complete_samples'] == 5


def test_failure_receipt_cannot_change_between_parse_and_ingestion(tmp_path, monkeypatch):
    _, _, rec, slot, parsed, _ = failed_panel(tmp_path, monkeypatch, {'wt': ValueError('bad chain')})
    path = slot.out_dir / 'protenix_completed.json'
    value = json.loads(path.read_text())
    value['state_failures'] = {}
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='receipt changed'):
        target_panel.ingest(None, rec, 1, parsed)


def test_failure_log_is_bound_and_failure_states_must_belong_to_panel(tmp_path, monkeypatch):
    _, _, rec, slot, parsed, context = failed_panel(tmp_path, monkeypatch, {'wt': 'oom'})
    log = next((slot.out_dir / 'wt').glob('*.log'))
    log.write_text('different failure')
    with pytest.raises(ValueError, match='failure artifact changed'):
        target_panel.ingest(None, rec, 1, parsed)
    value = json.loads((slot.out_dir / 'protenix_completed.json').read_text())
    value['state_failures'] = {'unrequested': 'ValueError: synthetic'}
    (slot.out_dir / 'protenix_completed.json').write_text(json.dumps(value))
    with pytest.raises(ValueError, match='Unrequested target-panel failure'):
        protenix.parse(slot.out_dir, context)


def test_sequence_only_hotspot_override_has_no_adapter_count_quota():
    from trex.campaign.execution_policy import ExecutionConfig
    positions = ['A' + str(i) for i in range(1, 17)]
    assert ExecutionConfig.parse({'sequence_only_hotspots': positions, 'tranche_config_path': 'fixture-prepared.json'}).sequence_only_hotspots == positions
    for invalid in ([], ['invalid'], ['A1', 2]):
        with pytest.raises(ValueError):
            ExecutionConfig.parse({'sequence_only_hotspots': invalid})


def test_administrative_stop_keeps_its_existing_policy_and_partial_cost(tmp_path, monkeypatch):
    adapter, state, rec, slot, _, _ = failed_panel(tmp_path, monkeypatch, {'wt': ValueError('bad chain')})
    slot.interruption_reason = 'allocation_deadline'
    ingest.settle(adapter, slot, cumulative_gpu_h=.1, final=True)
    rec = state['advisory_observations']['fixture']
    assert rec['failure_class'] == 'administrative_interrupt'
    assert rec['status'] == 'queued' and not rec['attempts'][0]['consumes_attempt']
    assert memory.receipt_body(rec)['aggregate']['complete_samples'] == 10
    assert state['spent_gpu_h'] == .1


def test_native_interruption_is_valid_failure_evidence(tmp_path, monkeypatch):
    from trex.observations.evaluation import EvaluationFailure
    adapter, state, rec, slot, _, _ = failed_panel(tmp_path, monkeypatch, {
        'wt': EvaluationFailure('administrative_interrupt', 'explicit native stop')})
    ingest.settle(adapter, slot, cumulative_gpu_h=.1, final=True)
    rec = state['advisory_observations']['fixture']
    assert memory.receipt_body(rec)['state_failures']['wt']['failure_class'] == 'administrative_interrupt'


def test_bad_command_diagnostic_does_not_hide_original_failure(tmp_path, monkeypatch):
    adapter, _, rec, slot, _, _ = failed_panel(tmp_path, monkeypatch, {'wt': 'malformed_command'})
    ingest.settle(adapter, slot, cumulative_gpu_h=.1, final=True)
    failure = memory.receipt_body(rec)['state_failures']['wt']
    assert failure['error_type'] == 'CalledProcessError'
    assert failure['failure_class'] == 'process_exit'
    assert 'diagnostic_error' in failure


def test_untyped_target_panel_failure_is_rejected(tmp_path, monkeypatch):
    _, _, rec, slot, _, context = failed_panel(tmp_path, monkeypatch, {'wt': ValueError('bad chain')})
    path = slot.out_dir / 'protenix_completed.json'
    data = json.loads(path.read_text())
    data['state_failures'] = {'wt': 'ValueError: historical chain mismatch'}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Invalid target-panel failure evidence'):
        protenix.parse(slot.out_dir, context)


def test_portable_panel_fragment_freezes_two_generic_states(tmp_path, monkeypatch):
    from trex.tests.fixtures.protenix_target_panel import authored
    from trex.observations.identity import r_sequence_input
    example = Path(__file__).resolve().parents[2] / 'examples/publication_campaign/target_panel.fields.json'
    entry = json.loads(example.read_text())['optional']['observations'][(target_panel.PID)]
    assert (entry['kind'], entry['lane']) == ((protocols.spec(target_panel.PID)['kind']), 'optional')
    definition = entry['config']
    panel = definition['target_panel']
    fixtures = authored(tmp_path)
    for state, fixture in zip(panel['states'], fixtures['states']):
        state.update(source=fixture['source'], chains=fixture['chains'],
                     scope='synthetic fixture', note='Synthetic input, not a scientific prediction.')
    baseline = frozen_case(tmp_path, monkeypatch)
    ref = panel['states'][0]
    sequence, _ = r_sequence_input([c for c, _ in ref['chains']], [s for _, s in ref['chains']], 'WYKLEVRA')
    frozen = target_panel.freeze(panel, sequence, baseline['predictor_runtime'], definition['sample_models'])
    assert frozen['reference_state'] == 'reference'
    assert [s['id'] for s in frozen['states']] == ['reference', 'comparison']
    assert all(s['sequence_input']['chains'][-1][1] == 'WYKLEVRA' for s in frozen['states'])
    assert all(s['sequence_input']['msa']['target_by_sequence'] for s in frozen['states'])
