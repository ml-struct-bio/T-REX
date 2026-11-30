"""Observation aggregation, request memory, receipt definitions, budgets, chain mapping and runtime hashing.

CPU only: synthetic structures (trex.tests.fixtures.observation_structures), synthetic
ledgers and fixture receipts. No predictor, GPU or provider is invoked.
"""
from __future__ import annotations

from trex.tests.fixtures.observations_request_lifecycle import campaign
from trex.tests.fixtures.observations_request_lifecycle import bridge
from trex.schemas import ActionCandidate
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.observations import ingest, protocols, r_pose
from trex.tests.fixtures.r_pose_support_and_evidence import _r_case
from trex.tests.fixtures.observations_request_lifecycle import obs
from trex.tests.fixtures.target_neutral_campaign import target_campaign
STRUCTURAL_ESM = 'esmfold2_complex_prediction'
ARCH = '00000000-0000-4000-8000-000000000001'

def _structural(record):
    record.update(protocol_id=STRUCTURAL_ESM, protocol_spec_sha256=protocols.spec_sha256(STRUCTURAL_ESM))
    record['frozen_input']['r_pose_policy'] = None
    return record

def test_fast_only_observation_aggregates_its_own_complete_samples(tmp_path):
    (record, row) = _r_case(tmp_path, models=('esmfold2_fast',))
    (body, metrics) = ingest._r(None, _structural(record), 1, row)
    aggregate = body['aggregate']
    assert metrics == {'complete_samples': 3.0, 'planned_samples': 3.0}
    assert (aggregate['planned_samples'], aggregate['complete_samples']) == (3, 3)
    assert aggregate['raw_label'] is None and aggregate['inconclusive_reason'] == r_pose.NO_PROFILE
    assert aggregate['model'] == 'esmfold2_fast'

def test_primary_model_keeps_the_aggregate_when_planned(tmp_path):
    (record, row) = _r_case(tmp_path)
    (body, _) = ingest._r(None, record, 1, row)
    assert body['aggregate']['model'] == 'esmfold2_full'
    assert body['aggregate']['planned_samples'] == 3 and body['aggregate']['complete_samples'] == 3

def test_protenix_mini_only_observation_is_complete(tmp_path):
    from trex.tests.fixtures.protenix_observation import protenix_case
    (record, row) = protenix_case(tmp_path)
    mini = 'protenix_mini_default_v0.5.0'
    record['frozen_input']['sample_models'] = [mini]
    row.artifacts['samples'] = json.dumps([{**s, 'model': mini} for s in json.loads(row.artifacts['samples'])])
    (body, metrics) = ingest._r(None, record, 1, row)
    assert metrics == {'complete_samples': 5.0, 'planned_samples': 5.0}
    assert body['aggregate']['complete_samples'] == 5 and body['aggregate']['model'] == mini

def test_aggregate_model_rule():
    assert r_pose.aggregate_model(['esmfold2_full', 'esmfold2_fast'], 'esmfold2_full') == 'esmfold2_full'
    assert r_pose.aggregate_model(['esmfold2_fast'], 'esmfold2_full') == 'esmfold2_fast'
    assert r_pose.aggregate_model(['protenix_mini_default_v0.5.0', 'protenix-v2'], 'protenix-v2') == 'protenix-v2'
    with pytest.raises(ValueError):
        r_pose.aggregate_model([], 'esmfold2_full')

def _observation_state(tmp_path, record, body, *, oid='r1', requests=None, queued_at=1000.0):
    path = tmp_path / f'{oid}.json'
    path.write_text(json.dumps(body))
    return {**record, 'observation_id': oid, 'status': 'complete', 'queued_at': queued_at, 'barrier_contract': 'advisory_non_blocking', 'failure_reason': None, 'failure_class': None, 'evaluation_keys': body.get('evaluation_keys', []), 'receipt': {'path': str(path), 'sha256': file_sha256(path)}, 'requests': requests if requests is not None else [{'decision_id': 'd', 'request_id': 'q'}]}

def test_compact_item_names_its_models_and_aggregate_model(tmp_path):
    (record, row) = _r_case(tmp_path, models=('esmfold2_fast',))
    (body, _) = ingest._r(None, _structural(record), 1, row)
    state = {'advisory_observations': {'r1': _observation_state(tmp_path, record, body)}}
    (_, view) = ingest.context_entries(SimpleNamespace(origin=ARCH), state)
    item = view['items'][0]
    assert item['models'] == ['esmfold2_fast']
    assert item['aggregate']['model'] == 'esmfold2_fast' and item['aggregate']['complete_samples'] == 3

def _export_state(record, receipt_record):
    return {'obligations': {'o': {'status': 'complete', 'canonical_primary': True, 'molecule_key': record['molecule_key'], 'frozen_input': {'file_sha256': record['frozen_input']['file_sha256']}}}, 'advisory_observations': {'r1': receipt_record}}

def _r_record(tmp_path, oid, molecule, source, samples, *, protocol=STRUCTURAL_ESM, models=('esmfold2_fast',), queued_at=1000.0, requests=None):
    body = {'samples': samples, 'aggregate': {}, 'pose_support': r_pose.DEFAULT_SUPPORT}
    record = {'observation_id': oid, 'kind': 'complex_prediction', 'protocol_id': protocol, 'molecule_key': molecule, 'request_key': digest(oid), 'input_ref': {'local_id': source}, 'frozen_input': {'source_ref': {'archive_id': ARCH, 'kind': 'result', 'local_id': source, 'row_sha256': digest(source)}, 'sample_models': list(models), 'sample_seeds': [0]}}
    return _observation_state(tmp_path, record, body, oid=oid, queued_at=queued_at, requests=requests)

def _sample(model, rmsd, plddt, contact, iptm, *, status='complete'):
    out = {'seed': 0, 'model': model, 'mapping_status': status, 'binder_ca_rmsd_after_target_fit_A': rmsd, 'binder_plddt': plddt, 'binder_target_pair_iptm_max': iptm}
    if contact is not None:
        out['contact_recovery'] = contact
    return out

def _native(rid, family):
    from trex.schemas import ResultRecord
    return ResultRecord(result_id=rid, parent_ids=[], target_id='t', method_family=family,  metrics={},   gpu_h=0.1, exit_status='ok')

def test_family_model_aggregates_of_existing_raw_diagnostics(tmp_path):
    import statistics
    from trex.observations import memory
    (fast, px) = ('esmfold2_fast', 'protenix-v2')
    rows = {'a': [_sample(fast, 1.0, 80.0, 0.5, 0.6)], 'b': [_sample(fast, 3.0, 70.0, None, 0.4)], 'c': [_sample(fast, 9.0, 50.0, 0.1, 0.2)], 'd': [_sample(fast, 2.0, 90.0, 0.9, 0.8, status='invalid')]}
    observations = {}
    for (i, (name, samples)) in enumerate(rows.items()):
        oid = f'esm_{name}'
        observations[oid] = _r_record(tmp_path, oid, digest(name), f'src_{name}', samples, queued_at=1000.0 + i)
    observations['px_a'] = _r_record(tmp_path, 'px_a', digest('a'), 'src_a', [{**_sample(px, 4.0, 60.0, 0.3, None), 'native_sample_index': k, 'native_binder_iptm': 0.1 * k} for k in range(5)], protocol='protenix_complex_prediction', models=(px,), queued_at=2000.0)
    state = {'archive_id': ARCH, 'obligations': {}, 'batches': {}, 'advisory_observations': observations}
    results = {f'src_{n}': _native(f'src_{n}', 'complexa_beam' if n != 'c' else 'bindcraft2') for n in rows}
    summary = memory.build(state, results)['advisory_observation_summary']
    families = summary['kinds']['complex_prediction']['by_generating_family']
    beam = families['complexa_beam']['raw_diagnostics_by_model']
    assert set(beam) == {fast, px}
    esm = beam[fast]
    assert esm['n_designs'] == 2 and esm['n_complete_samples'] == 2
    rmsd = esm['binder_ca_rmsd_after_target_fit_A']
    assert rmsd == {'n': 2, 'median': 2.0, 'p25': 1.5, 'p75': 2.5}
    assert esm['contact_recovery'] == {'n': 1, 'median': 0.5, 'p25': 0.5, 'p75': 0.5}
    assert esm['binder_plddt']['median'] == statistics.median([80.0, 70.0])
    assert esm['binder_target_pair_iptm_max']['n'] == 2
    protenix = beam[px]
    assert protenix['n_designs'] == 1 and protenix['n_complete_samples'] == 5
    assert protenix['binder_plddt'] == {'n': 5, 'median': 60.0, 'p25': 60.0, 'p75': 60.0}
    assert protenix['binder_target_pair_iptm_max'] == {'n': 0} and esm['native_binder_iptm'] == {'n': 0}
    assert protenix['native_binder_iptm']['n'] == 5 and protenix['native_binder_iptm']['median'] == pytest.approx(0.2)
    other = families['bindcraft2']['raw_diagnostics_by_model'][fast]
    assert other['n_designs'] == 1 and other['binder_ca_rmsd_after_target_fit_A']['median'] == 9.0
    assert set(esm) == {'n_designs', 'n_complete_samples', *memory.RAW_DIAGNOSTIC_KEYS}
    assert 'raw_diagnostics_by_model' in summary['rule']
OPERATOR = [{'decision_id': 'operator:auto', 'request_id': 'auto:x', 'authority': 'operator_policy'}]

def test_operator_policy_records_do_not_crowd_out_llm_requests(tmp_path):
    observations = {}
    llm = _r_record(tmp_path, 'llm', digest('llm'), 'src_llm', [_sample('esmfold2_full', 1.0, 80.0, 0.5, 0.5)], queued_at=1.0, models=('esmfold2_full',))
    observations['llm'] = llm
    for i in range(20):
        oid = f'auto{i:02d}'
        observations[oid] = _r_record(tmp_path, oid, digest(oid), f'src_{oid}', [_sample('esmfold2_fast', 1.0, 80.0, 0.5, 0.5)], queued_at=100.0 + i, requests=copy.deepcopy(OPERATOR))
    observations['auto00']['requests'].append({'decision_id': 'd2', 'request_id': 'q2'})
    (entries, view) = ingest.context_entries(SimpleNamespace(origin=ARCH), {'advisory_observations': observations})
    shown = {item['detail_ref']['local_id'].split(':', 1)[1] for item in view['items']}
    assert shown == {'llm', 'auto00'}
    assert view['shown'] == 2 and view['total'] == 21 and (view['operator_policy_records'] == 19)
    assert len(entries) == 21
    assert 'operator' in view['meaning']

def test_alternate_pose_records_have_a_memory_channel(tmp_path):
    from trex.observations import memory
    body = {'metrics': {'pLDDT': 91.0, 'iPAE': 0.2, 'binder_scRMSD': 1.1}, 'rmsd_definition': 'binder_cofold_self_aligned_CA_RMSD_A'}
    record = {'observation_id': 'alt', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_binder_aligned', 'molecule_key': digest('m'), 'request_key': digest('k'), 'input_ref': {'local_id': 'src'}, 'frozen_input': {'source_ref': {'archive_id': ARCH, 'kind': 'result', 'local_id': 'src', 'row_sha256': digest('src')}}}
    state = {'archive_id': ARCH, 'obligations': {}, 'batches': {}, 'advisory_observations': {'alt': _observation_state(tmp_path, record, body, oid='alt')}}
    out = memory.build(state, {'src': _native('src', 'complexa_beam')})
    block = out['advisory_observation_summary']['kinds']['af2_refold']
    assert block['observations'] == 1 and block['by_status'] == {'complete': 1}
    assert block['by_generating_family']['complexa_beam']['designs'] == 1
    assert out['advisory_mouse_designs']['total'] == 0
MOUSE_METRICS = {'pLDDT': 80.0, 'iPAE': 0.2, 'RMSD_A': 1.1, 'target_frame_RMSD_A': 7.5}

@pytest.mark.parametrize('body,name,definition', [({'rmsd_definition': 'binder_cofold_self_aligned_CA_RMSD_A'}, 'binder_scRMSD_binder_aligned_A', 'binder_cofold_self_aligned_CA_RMSD_A'), ({'axes_profile': 'canonical_af2_binder_aligned'}, 'binder_scRMSD_binder_aligned_A', 'binder_cofold_self_aligned_CA_RMSD_A'), ({'protocol_id': 'mouse_af2_refold'}, 'binder_scRMSD_binder_aligned_A', 'binder_cofold_self_aligned_CA_RMSD_A'), ({}, 'RMSD_A', None)])
def test_mouse_rmsd_is_named_by_the_receipt_definition(body, name, definition):
    from trex.observations.memory import mouse_metrics_view
    view = mouse_metrics_view({'metrics': dict(MOUSE_METRICS), 'metric_units': {'RMSD_A': 'Angstrom'}, **body})
    assert view['metrics'][name] == 1.1
    assert view['metrics']['native_fixed_chain_RMSD_A_diagnostic'] == 7.5
    assert view.get('metric_definitions', {}).get(name) == definition
    assert ('binder_scRMSD_C3min_A' in view['metrics']) == (name == 'binder_scRMSD_C3min_A')

def test_compact_mouse_items_carry_and_use_the_receipt_definition(tmp_path):
    from trex.execution.campaign_runtime import name_mouse_item_metrics
    body = {'metrics': dict(MOUSE_METRICS), 'axes_profile': 'canonical_af2_binder_aligned', 'rmsd_definition': 'binder_cofold_self_aligned_CA_RMSD_A'}
    record = {'observation_id': 'm', 'kind': 'mouse_refold', 'protocol_id': 'mouse_af2_refold', 'molecule_key': digest('m'), 'request_key': digest('k'), 'input_ref': {'local_id': 's'}, 'frozen_input': {}}
    state = {'advisory_observations': {'m': _observation_state(tmp_path, record, body, oid='m')}}
    (_, view) = ingest.context_entries(SimpleNamespace(origin=ARCH), state)
    item = name_mouse_item_metrics(view)['items'][0]
    assert item['rmsd_definition'] == 'binder_cofold_self_aligned_CA_RMSD_A'
    assert item['metrics']['binder_scRMSD_binder_aligned_A'] == 1.1 and 'binder_scRMSD_C3min_A' not in item['metrics']

def test_alternate_pose_rejected_when_af2_observation_adapter_unregistered(obs, tmp_path, monkeypatch):
    from trex.execution.control_actions import ActionRejected
    from trex.schemas import ActionCandidate
    from trex.tests.fixtures.tranche_controller import add_final, write_pdb
    from trex.tests.fixtures.observations_request_lifecycle import admit, item, ref_of, reproject
    (adapter, evidence) = obs
    other = tmp_path / 'alternate.pdb'
    write_pdb(other, shift=0.5)
    candidate = next((c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id == 'g'))
    add_final((adapter, candidate, None), 'alt', path=other, ordinal=1)
    adapter.observe_generation(candidate, cumulative_gpu_h=0.0, final=True)
    monkeypatch.setattr(protocols, '_adapter_registered', lambda family: family != 'observation_af2')
    evidence = reproject(adapter, evidence)
    primary = admit(adapter, evidence, [item(ref_of(evidence), pid='canonical_af2_target_aligned', kind='af2_refold')], 'p1', 'dp1')
    assert primary['observation_requests'][0]['mode'] == 'canonical_primary_admission'
    evidence = reproject(adapter, evidence)
    revision = adapter.ledger.read()['revision']
    with pytest.raises(ActionRejected) as error:
        admit(adapter, evidence, [item(ref_of(evidence, 'alt'), pid='canonical_af2_target_aligned', kind='af2_refold', rid='a1')], 'p2', 'dp2')
    assert error.value.code == 'observation_unavailable'
    assert adapter.ledger.read()['revision'] == revision
    card = evidence.task_context['observation_protocols']['canonical_af2_target_aligned']['observation_card']
    assert card['alternate_pose']['executable'] is False
    assert 'execution_adapter_not_registered' in card['alternate_pose']['unavailable_reason']

def test_canonical_L_cost_card(obs):
    from trex.execution.tranches import MAX_ATTEMPTS
    (adapter, evidence) = obs
    card = evidence.task_context['observation_protocols']['canonical_af2_target_aligned']['observation_card']
    per_attempt = adapter.config['canonical_evaluation_attempt_cap_s'] / 3600
    assert card['cost']['per_attempt_gpu_h'] == pytest.approx(per_attempt)
    assert card['cost']['max_attempts'] == MAX_ATTEMPTS
    assert card['cost']['request_reserved_gpu_h'] == pytest.approx(per_attempt * MAX_ATTEMPTS)
    assert card['alternate_pose']['executable'] is True
    assert 'never' in card['question'] and card['credit'].startswith('canonical primary')
from trex.tests.fixtures.automatic_cross_evaluation import BOLTZ, dual
from trex.tests.fixtures.automatic_observations import positive

def test_predictor_runtime_is_stored_once_and_still_reaches_the_worker(dual):
    from trex.observations import automatic, ledger
    (adapter, evidence, row) = dual
    automatic.ensure(adapter, evidence, [row], remaining_wall_h=1)
    record = next((r for r in ledger.records(adapter.ledger.read()).values() if r['protocol_id'] == BOLTZ['protocol_id']))
    runtime = record['request_identity']['extra']['predictor_runtime']
    assert runtime['python'] == 'fixture-only'
    assert 'predictor_runtime' not in record['frozen_input']
    candidate = next((c for c in adapter.observation_candidates() if c.config_delta['observation_id'] == record['observation_id']))
    assert candidate.config_delta['frozen']['predictor_runtime'] == runtime

@pytest.mark.parametrize('axes_profile,expected', [('canonical_af2_binder_aligned', {}), ('canonical_af2_target_aligned', None)])
def test_alternate_pose_receipt_endpoints_follow_the_campaign_profile(axes_profile, expected):
    from trex import observations
    record = {'observation_id': 'o', 'request_key': digest('k'), 'request_identity_sha256': digest('i'), 'kind': 'af2_refold', 'protocol_id': axes_profile, 'protocol_spec_sha256': digest('s'), 'molecule_key': digest('m'), 'input_ref': {'local_id': 'x'}, 'frozen_input': {'axes_profile': axes_profile}}
    endpoints = ingest._base(record, 1)['experimental_endpoints']
    assert endpoints == (observations.EXPERIMENTAL_UNMEASURED if expected is None else expected)

@pytest.mark.parametrize('pid,sequence_only', [('esmfold2_complex_prediction', True), ('protenix_complex_prediction', False), ('boltz2_complex_prediction', False)])
def test_card_question_states_the_frozen_conditioning(pid, sequence_only):
    from trex.execution.observation_descriptions import describe
    adapter = SimpleNamespace(config={})
    question = describe(adapter, pid, {'attempt_cap_s': 600})['question']
    assert ('sequence-only' in question) == sequence_only
    if not sequence_only:
        assert 'MSA' in question

def _second_member(adapter, evidence, tmp_path, row, *, cluster='cluster-A'):
    """A second completed canonical strict L (another molecule) in the same Foldseek cluster."""
    from dataclasses import replace
    from trex.identity import RecordRef
    from trex.schemas import ActionCandidate, ResultRecord, to_jsonable
    from trex.tests.fixtures.tranche_controller import add_final, write_pdb
    from trex.tests.fixtures.observations_request_lifecycle import admit, item, ref_of, reproject
    other = tmp_path / 'second_member.pdb'
    write_pdb(other, binder='HIS')
    candidate = next((c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id == 'g'))
    add_final((adapter, candidate, None), 'r2', path=other, ordinal=1)
    adapter.observe_generation(candidate, cumulative_gpu_h=0.0, final=True)
    evidence = reproject(adapter, evidence)
    admit(adapter, evidence, [item(ref_of(evidence, 'r2'), pid='canonical_af2_target_aligned', kind='af2_refold', rid='c2')], 'c2', 'dc2')
    second = ResultRecord('L2', ['r2'], adapter.target.target_id, 'structure_refilter',  dict(row.metrics),   0.001, 'ok', {k: v for (k, v) in row.bins.items() if k != 'foldseek_su'})
    adapter.archive.append(second)
    typed = RecordRef(adapter.origin, 'result', 'L2', digest(to_jsonable(second))).to_dict()
    oid = next((o for (o, v) in adapter.ledger.read()['obligations'].items() if v['status'] != 'complete'))
    adapter.ledger.claim_evaluation(oid, token='canonical2')
    adapter.ledger.finish_evaluation(oid, token='canonical2', cumulative_gpu_h=0.001, evaluation_key=digest('canonical2'), receipt_ref=typed)
    return (reproject(adapter, evidence), replace(second, bins={**second.bins, 'foldseek_su': cluster}))

def _fail_terminally(adapter, oid):
    from trex.observations import ledger
    ledger.claim(adapter.ledger, oid, token='fail-' + oid[:8])
    ledger.finish(adapter.ledger, oid, token='fail-' + oid[:8], cumulative_gpu_h=0.01, failure_reason='fixture: R input rejected', failure_class='input_invalid')

def _review(adapter):
    return adapter.ledger.read()['automatic_observation']['last_review']

def test_failed_observation_does_not_cover_its_cluster(positive, tmp_path):
    from trex.observations import automatic, ledger
    (adapter, evidence, row) = positive
    automatic.ensure(adapter, evidence, [row], remaining_wall_h=1)
    first = next(iter(ledger.records(adapter.ledger.read())))
    _fail_terminally(adapter, first)
    automatic.ensure(adapter, evidence, [row], remaining_wall_h=1)
    review = _review(adapter)
    assert review['status_counts'] == {'failed_observations_only': 1}
    assert review['refusals'][0]['cluster'] == 'cluster-A'
    (evidence, second) = _second_member(adapter, evidence, tmp_path, row)
    automatic.ensure(adapter, evidence, [row, second], remaining_wall_h=1)
    records = ledger.records(adapter.ledger.read())
    assert _review(adapter)['status_counts'] == {'admitted': 1}
    assert len(records) == 2 and records[first]['status'] == 'incomplete'
    new = next((r for (oid, r) in records.items() if oid != first))
    assert new['input_ref']['local_id'] == 'L2' and new['status'] == 'queued'
    automatic.ensure(adapter, evidence, [row, second], remaining_wall_h=1)
    assert _review(adapter)['status_counts'] == {'covered': 1}

def test_member_specific_refusal_tries_the_next_member(positive, tmp_path, monkeypatch):
    from trex.observations import automatic, ledger
    (adapter, evidence, row) = positive
    (evidence, second) = _second_member(adapter, evidence, tmp_path, row)
    first_molecule = adapter.ledger.read()['obligations'][next((o for (o, v) in adapter.ledger.read()['obligations'].items() if v['receipt_ref']['local_id'] == 'L1'))]['molecule_key']
    add = ledger.add

    def ph_lane_add(state, **kw):
        if kw['molecule_key'] == first_molecule:
            raise ValueError('pH-lane observation needs a configured pH reservation')
        return add(state, **kw)
    monkeypatch.setattr(ledger, 'add', ph_lane_add)
    for _ in range(2):
        automatic.ensure(adapter, evidence, [row, second], remaining_wall_h=1)
    records = list(ledger.records(adapter.ledger.read()).values())
    assert len(records) == 1 and records[0]['input_ref']['local_id'] == 'L2'
    history = adapter.ledger.read()['automatic_observation']['review_history']
    assert history[-1]['status_counts'] == {'admitted': 1}
    assert history[-1]['refusals'] == [{'reason': 'unavailable:ValueError', 'cluster': 'cluster-A', 'result_id': 'L1', 'sample': 'esmfold2_complex_prediction:esmfold2_fast:0', 'detail': 'pH-lane observation needs a configured pH reservation'}]
    assert _review(adapter)['status_counts'] == {'covered': 1}

def test_automatic_observations_are_core_lane_even_for_a_paired_block(positive, tmp_path, monkeypatch):
    """Automatic cross-predictor work is charged to the core lane (the
    15% automatic cap), never to the bounded pH reservation of a paired block's molecule."""
    from trex.execution import tranches
    from trex.observations import automatic, ledger
    (adapter, evidence, row) = positive
    total = adapter.ledger.read()['total_gpu_h']
    adapter.ledger.configure_ph({'gpu_h': total * 0.05, 'cpu_core_h': 1.0, 'total_cpu_core_h': 10.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=1)
    check = tranches._check_budget

    def ph_full(state, before=None):
        if any((r.get('cost_lane') == 'ph' for r in ledger.records(state).values())):
            raise ValueError('pH commitment exceeds its bounded reservation')
        return check(state, before)
    monkeypatch.setattr(tranches, '_check_budget', ph_full)
    monkeypatch.setattr(ledger, 'cost_lane_for', lambda state, batch_id: 'ph')
    automatic.ensure(adapter, evidence, [row], remaining_wall_h=1)
    assert _review(adapter)['status_counts'] == {'admitted': 1}
    records = list(ledger.records(adapter.ledger.read()).values())
    assert len(records) == 1 and records[0]['cost_lane'] == 'core'

def test_v1_campaign_budget_refusal_is_typed_with_its_subject(positive):
    from trex.observations import automatic
    (adapter, evidence, row) = positive
    adapter.config['automatic_observation']['max_gpu_fraction'] = 1.0
    adapter.ledger._mutate('fixture_budget', {}, lambda state: state.update(total_gpu_h=1.0, spent_gpu_h=0.8))
    automatic.ensure(adapter, evidence, [row], remaining_wall_h=1)
    review = _review(adapter)
    assert review['status_counts'] == {'campaign_budget': 1}
    refusal = review['refusals'][0]
    assert (refusal['reason'], refusal['result_id'], refusal['cluster']) == ('campaign_budget', 'L1', 'cluster-A')
    assert 'ceiling' in refusal['detail']

def test_refusals_and_review_history_are_bounded(positive):
    from dataclasses import replace
    from trex.observations import automatic
    (adapter, evidence, row) = positive
    adapter.config['automatic_observation']['max_gpu_fraction'] = 0.001
    rows = [replace(row, bins={**row.bins, 'foldseek_su': f'cluster-{i}'}) for i in range(automatic.MAX_REFUSALS + 3)]
    revision = None
    for tick in range(automatic.REVIEW_HISTORY + 4):
        automatic.ensure(adapter, evidence, rows[:1 + tick % len(rows)], remaining_wall_h=1)
        state = adapter.ledger.read()
        if tick == 0:
            revision = state['revision']
    memory = adapter.ledger.read()['automatic_observation']
    assert len(memory['review_history']) == automatic.REVIEW_HISTORY
    widest = max([memory['last_review'], *memory['review_history']], key=lambda r: r['cluster_count'])
    assert len(widest['refusals']) <= automatic.MAX_REFUSALS
    before = adapter.ledger.read()['revision']
    automatic.ensure(adapter, evidence, rows[:1 + (automatic.REVIEW_HISTORY + 3) % len(rows)], remaining_wall_h=1)
    assert adapter.ledger.read()['revision'] == before and revision is not None

def test_finite_v2_cap_of_allocated_worker_gpu_h_with_separate_gpu_h(dual):
    from trex.observations import automatic, ledger
    (adapter, evidence, row) = dual
    policy = adapter.config['automatic_observation']
    policy['max_gpu_fraction'] = 0.15
    adapter.ledger._mutate('fixture_allocation', {}, lambda state: state.update(total_gpu_h=3.0))
    automatic.ensure(adapter, evidence, [row], remaining_wall_h=1)
    state = adapter.ledger.read()
    review = state['automatic_observation']['last_review']
    assert review['status_counts'] == {'admitted': 1, 'automatic_budget': 1}
    assert review['refusals'][0]['reason'] == 'automatic_budget' and review['refusals'][0]['result_id'] == 'L1'
    summary = automatic.summary(state, policy)
    assert summary['max_gpu_h'] == pytest.approx(0.45)
    accounting = summary['gpu_h_accounting']
    assert accounting['allocated_worker_gpu_h'] == 3.0 and accounting['cap_gpu_h'] == pytest.approx(0.45)
    assert accounting['reserved_gpu_h'] == pytest.approx(1 / 3) and accounting['charged_gpu_h'] == 0
    oid = next(iter(ledger.records(state)))
    ledger.claim(adapter.ledger, oid, token='t1')
    ledger.finish(adapter.ledger, oid, token='t1', cumulative_gpu_h=0.05, failure_reason='fixture', failure_class='timeout')
    accounting = automatic.summary(adapter.ledger.read(), policy)['gpu_h_accounting']
    assert accounting['charged_gpu_h'] == pytest.approx(0.05)
    assert accounting['charged_fraction_of_allocated'] == pytest.approx(0.05 / 3)
    assert accounting['by_sample']['esmfold2_complex_prediction:esmfold2_fast:0']['charged_gpu_h'] == pytest.approx(0.05)

def _bent_protomer(sequence, chain_angle=0.0):
    import numpy as np
    from trex.tests.fixtures import observation_structures as fx
    rows = fx.protomer(sequence, angle=chain_angle)
    return [(n, aa, {a: xyz + np.array([0.4 * (i % 3), 0.3 * (i % 2), 0.0]) for (a, xyz) in atoms.items()}) for (i, (n, aa, atoms)) in enumerate(rows)]

def _labelled_case(tmp_path, target_chain, binder_chain):
    """A structural R admission of a design whose campaign target chain is ``target_chain``."""
    from trex.identity import pose_identity
    from trex.tests.fixtures import observation_structures as fx
    tmp_path.mkdir(parents=True, exist_ok=True)
    design = fx.write_pdb(tmp_path / 'design.pdb', {target_chain: _bent_protomer(fx.TARGET_SEQUENCE), binder_chain: fx.binder(angle=0.0)})
    identity = pose_identity(design, target_chains=(target_chain,), binder_chain=binder_chain)
    receipt = tmp_path / 'qualification.json'
    receipt.write_text(json.dumps({'runtime_identity': {k: digest(k) for k in ('asset_digest', 'environment_sha256', 'plugin_source_sha256', 'integration_sha256', 'worker_sha256')}}))
    profile = {'target_id': 'T', 'target_chains': [target_chain], 'scope': 'fixture', 'structure_sha256': digest('s'), 'sequence_sha256': digest('q'), 'mapping_sha256': digest('m')}
    adapter = SimpleNamespace(target=SimpleNamespace(chain_ids=[target_chain]), target_profile=profile)
    frozen = {'path': str(design), 'file_sha256': file_sha256(design), 'reference_path': str(design), 'reference_sha256': file_sha256(design), 'pose_sha256': identity['pose_sha256'], 'identity': identity, 'reference_identity': identity, 'chain_map': {'target_chains': [target_chain], 'binder_chain': binder_chain}}
    row = {'frozen_input': frozen, 'molecule_key': identity['molecule_key'], 'source_ref': {}}
    entry = {'config': {'qualification_receipt': str(receipt), 'attempt_cap_s': 600, 'sample_models': ['esmfold2_fast'], 'sample_seeds': [0]}, 'protocol_spec_sha256': protocols.spec_sha256(STRUCTURAL_ESM)}
    from trex.observations.requests import _full_ecd
    prepared = _full_ecd(adapter, {}, {}, row, {'protocol_id': STRUCTURAL_ESM, 'kind': 'complex_prediction'}, entry)
    return (prepared, design)

@pytest.mark.parametrize('target_chain,binder_chain', [('A', 'B'), ('E', 'B'), ('C', 'B'), ('B', 'A')])
def test_r_input_labels_chains_positionally(tmp_path, target_chain, binder_chain):
    from trex.methods.catalog import import_plugin
    from trex.methods.contracts import target_identity
    from trex.tests.fixtures import observation_structures as fx
    (prepared, _) = _labelled_case(tmp_path, target_chain, binder_chain)
    frozen = prepared['frozen']
    assert frozen['sequence_input']['chains'] == [['A', fx.TARGET_SEQUENCE], ['B', fx.BINDER_SEQUENCE]]
    assert (frozen['target_chains'], frozen['binder_chain']) == (['A'], 'B')
    assert frozen['chain_labels']['campaign_target_chains'] == [target_chain]
    assert frozen['chain_labels']['target_labels'] == ['A'] and frozen['chain_labels']['binder_label'] == 'B'
    target_pdb = fx.write_pdb(tmp_path / 'target.pdb', {target_chain: _bent_protomer(fx.TARGET_SEQUENCE)})
    launch = {'target': target_identity(target_pdb, [target_chain]), 'parent': {'binder_sequence': fx.BINDER_SEQUENCE}, 'protocol': {'observation': {'sequence_input': frozen['sequence_input']}}}
    assert import_plugin('trex_esmfold2_r.native').chain_plan(launch) == (['A', 'B'], [fx.TARGET_SEQUENCE, fx.BINDER_SEQUENCE])

def test_chain_e_prediction_ingests_against_the_design_chain(tmp_path):
    import numpy as np
    from trex.tests.fixtures import observation_structures as fx
    (prepared, design) = _labelled_case(tmp_path / 'case', 'E', 'B')
    out = tmp_path / 'r_out'
    out.mkdir()
    fx.write_pdb(out / 'sample_0.pdb', {'A': _bent_protomer(fx.TARGET_SEQUENCE), 'B': fx.binder(angle=0.0)})
    n = len(fx.TARGET_SEQUENCE) + len(fx.BINDER_SEQUENCE)
    np.savez_compressed(out / 'confidence_0.npz', plddt_fraction=np.full(n, 0.8), pae=np.full((n, n), 5.0))
    (out / 'assessment_0.json').write_text(json.dumps({'metrics': {'esmfold2_r_multichain_iptm': 0.6}}))
    (out / 'launch.json').write_text('{}')
    meta = [{'seed': 0, 'model': 'esmfold2_fast', 'pdb': 'sample_0.pdb', 'confidence': 'confidence_0.npz', 'assessment': 'assessment_0.json', 'files': {}}]
    record = {'observation_id': 'o', 'request_key': digest('k'), 'request_identity_sha256': digest('i'), 'kind': 'complex_prediction', 'protocol_id': STRUCTURAL_ESM, 'protocol_spec_sha256': protocols.spec_sha256(STRUCTURAL_ESM), 'molecule_key': digest('m'), 'input_ref': {'local_id': 'x'}, 'frozen_input': prepared['frozen']}
    row = SimpleNamespace(artifacts={'output_dir': str(out), 'samples': json.dumps(meta), 'method_launch': str(out / 'launch.json')})
    (body, metrics) = ingest._r(None, record, 1, row)
    assert metrics == {'complete_samples': 1.0, 'planned_samples': 1.0}
    sample = body['samples'][0]
    assert sample['mapping_status'] == 'complete' and sample['contact_recovery'] == 1
    assert sample['binder_ca_rmsd_after_target_fit_A'] == pytest.approx(0.0, abs=1e-06)

def test_qualification_binding_check_uses_the_admission_construction(target_campaign, tmp_path, monkeypatch):
    from trex.methods import contracts
    from trex.tests.fixtures.common_observation_input_binding import PIDS, bind, setup, write
    pid = PIDS[2]
    (definition, profile, registry, receipt, path) = setup(target_campaign(), tmp_path, pid)
    receipt['predictor_runtime'] = {'synthetic': 'validator spy only'}
    write(path, receipt, registry, pid)
    identity = contracts.target_identity
    monkeypatch.setattr(contracts, 'target_identity', lambda pdb, chains: {**identity(pdb, chains), 'chain': 'E'})
    calls = []
    monkeypatch.setattr('trex.observations.protenix.validate_runtime', lambda runtime, spec, models, *, protocol_id: calls.append(spec))
    bind(definition, profile, registry, tmp_path / 'run')
    assert calls[0]['chains'] == [['A', 'AAAAAAAA'], ['B', '']]

@pytest.mark.parametrize('pid', ['esmfold2_complex_prediction', 'esmfold2_complex_prediction'])
def test_esmfold2_r_spec_declares_its_sample_plan(pid):
    from trex.observations.requests import _r_sample_plan
    spec = protocols.spec(pid)
    assert spec['sample_models'] == ['esmfold2_full', 'esmfold2_fast']
    assert spec['default_sample_models'] == ['esmfold2_full'] and spec['primary_model'] == 'esmfold2_full'
    assert 'not Fast' not in spec['predictor']['checkpoint']
    assert _r_sample_plan(spec, {}) == (spec['sample_budget']['seeds'], ['esmfold2_full'])
    assert _r_sample_plan(spec, {'sample_models': ['esmfold2_fast'], 'sample_seeds': [0]}) == ([0], ['esmfold2_fast'])

def test_protocol_bundle_copies_are_byte_identical():
    root = Path(__file__).resolve().parents[2]
    assert (root / 'config/trex/observation_protocols_v2.json').read_bytes() == (root / 'trex/data/config/trex/observation_protocols_v2.json').read_bytes()

def _esm_runtime(tmp_path, models):
    from trex.methods.contracts import sha256
    (cache, assets, revisions) = (tmp_path / 'hf', {}, {})
    for (i, model) in enumerate(models):
        revision = f'{i + 1:040x}'
        folder = cache / ('models--' + model.replace('/', '--'))
        (folder / 'refs').mkdir(parents=True)
        (folder / 'refs/main').write_text(revision)
        snapshot = folder / 'snapshots' / revision
        snapshot.mkdir(parents=True)
        weights = snapshot / 'model.safetensors'
        weights.write_text(model)
        assets[str(weights.absolute())] = sha256(weights)
        revisions[model] = revision
    ccd = tmp_path / 'ccd.pkl'
    ccd.write_text('ccd')
    assets[str(ccd.absolute())] = sha256(ccd)
    return {'assets': assets, 'models': revisions, 'hf_hub_cache': str(cache), 'ccd_path': str(ccd)}

def test_every_planned_checkpoint_must_be_pinned_and_hash_bound(tmp_path):
    from trex.methods.catalog import import_plugin
    adapter = import_plugin('trex_esmfold2_r.adapter')
    full_only = _esm_runtime(tmp_path / 'a', ['biohub/ESMFold2', 'biohub/ESMC-6B'])
    adapter.validate_assets(full_only)
    adapter.validate_planned_assets(full_only, ['esmfold2_full'])
    with pytest.raises(ValueError):
        adapter.validate_planned_assets(full_only, ['esmfold2_full', 'esmfold2_fast'])
    both = _esm_runtime(tmp_path / 'b', ['biohub/ESMFold2', 'biohub/ESMFold2-Fast', 'biohub/ESMC-6B'])
    adapter.validate_planned_assets(both, ['esmfold2_fast'])
    with pytest.raises(ValueError):
        adapter.validate_planned_assets(both, ['esmfold2_fast', 'esmfold2_fast'])

def test_worker_refuses_an_unbound_planned_checkpoint_before_loading(tmp_path):
    from trex.methods.catalog import import_plugin
    native = import_plugin('trex_esmfold2_r.native')
    launch = {'runtime': _esm_runtime(tmp_path, ['biohub/ESMFold2', 'biohub/ESMC-6B']), 'protocol': {'observation': {'sample_models': ['esmfold2_fast'], 'sample_seeds': [0]}}}
    with pytest.raises(ValueError, match='model set is missing'):
        native.run_r(tmp_path, launch)

def _counting_hash(monkeypatch):
    """Count every full-file hash of the observation runtime paths (af2_observation.file_sha256 and each backend's _sha)."""
    import trex.af2_observation as af2_observation
    from trex.observations import backends, boltz2, protenix
    calls = []

    def counting(original):

        def counted(path):
            calls.append(str(path))
            return original(path)
        return counted
    monkeypatch.setattr(af2_observation, 'file_sha256', counting(af2_observation.file_sha256))
    for module in (backends, boltz2, protenix):
        monkeypatch.setattr(module, '_sha', counting(module._sha))
    return calls

def test_boltz_runtime_is_hashed_once_per_stat_identity(tmp_path, monkeypatch):
    import hashlib
    import os
    from trex.observations import backends
    from trex.observations.boltz2 import validate_runtime
    monkeypatch.setattr(backends, 'CACHED_HASH_MIN_BYTES', 0)
    msa = tmp_path / 'target.csv'
    msa.write_text('key,sequence\n-1,ACDE\n')
    checkpoint = tmp_path / 'checkpoint.ckpt'
    checkpoint.write_bytes(b'x' * 4096)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    runtime = {'python': str(checkpoint), 'cache': str(tmp_path), 'checkpoint': str(checkpoint), 'target_msa': str(msa), 'target_msa_sha256': sha(msa), 'files': {str(msa): sha(msa), str(checkpoint): sha(checkpoint)}}
    spec = {'chains': [['A', 'ACDE'], ['B', 'WY']]}
    calls = _counting_hash(monkeypatch)
    for _ in range(5):
        validate_runtime(runtime, spec)
    assert sorted(calls) == sorted(runtime['files'])
    checkpoint.write_bytes(b'y' * 4096)
    stat = checkpoint.stat()
    os.utime(checkpoint, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9))
    with pytest.raises(ValueError, match='changed'):
        validate_runtime(runtime, spec)

def test_small_runtime_files_are_rehashed_every_time(tmp_path):
    """A same-size MSA rewrite inside the timestamp granularity is still detected."""
    import hashlib
    from trex.observations.boltz2 import validate_runtime
    msa = tmp_path / 'target.csv'
    msa.write_text('key,sequence\n-1,ACDE\n')
    checkpoint = tmp_path / 'checkpoint.ckpt'
    checkpoint.write_bytes(b'x' * 4096)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    runtime = {'python': str(checkpoint), 'cache': str(tmp_path), 'checkpoint': str(checkpoint), 'target_msa': str(msa), 'target_msa_sha256': sha(msa), 'files': {str(msa): sha(msa), str(checkpoint): sha(checkpoint)}}
    spec = {'chains': [['A', 'ACDE'], ['B', 'WY']]}
    validate_runtime(runtime, spec)
    msa.write_text('key,sequence\n-1,AAAA\n')
    with pytest.raises(ValueError, match='changed'):
        validate_runtime(runtime, spec)

def test_protenix_runtime_is_hashed_once_per_stat_identity(tmp_path, monkeypatch):
    import hashlib
    from trex.observations import backends, protenix
    monkeypatch.setattr(backends, 'CACHED_HASH_MIN_BYTES', 0)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (repo, data) = (tmp_path / 'repo', tmp_path / 'data')
    files = [repo / 'runner/inference.py', repo / 'configs/configs_model_type.py', repo / 'configs/configs_base.py', repo / 'configs/configs_inference.py', data / 'common/components.cif', data / 'common/components.cif.rdkit_mol.pkl', tmp_path / 'python', tmp_path / 'protenix-v2.pt']
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name)
    msa = tmp_path / 'target.a3m'
    msa.write_text('>query\nACDE\n')
    runtime = {'python': str(tmp_path / 'python'), 'repo': str(repo), 'data_root': str(data), 'checkpoints': {'protenix-v2': str(tmp_path / 'protenix-v2.pt')}, 'target_msas': {hashlib.sha256(b'ACDE').hexdigest(): str(msa)}, 'files': {str(p): sha(p) for p in [*files, msa]}}
    spec = {'chains': [['A', 'ACDE'], ['B', 'WY']]}
    calls = _counting_hash(monkeypatch)
    for _ in range(3):
        protenix.validate_runtime(runtime, spec, ['protenix-v2'])
    assert sorted(calls) == sorted(runtime['files'])

def test_protocol_view_verifies_the_predictor_runtime_outside_admission(obs, tmp_path, monkeypatch):
    import hashlib
    from trex.tests.fixtures.observations_request_lifecycle import RUNTIME, qualify
    (adapter, _) = obs
    pid = 'boltz2_complex_prediction'
    checkpoint = tmp_path / 'boltz.ckpt'
    checkpoint.write_bytes(b'weights')
    runtime = {'files': {str(checkpoint): hashlib.sha256(b'weights').hexdigest()}}
    config = {**qualify(adapter, tmp_path, pid, runtime_identity=RUNTIME, predictor_runtime=runtime), 'attempt_cap_s': 600}
    calls = _counting_hash(monkeypatch)
    assert protocols.entry(adapter, pid, config)['executable'] is True
    assert str(checkpoint) in calls
    checkpoint.write_bytes(b'changed')
    entry = protocols.entry(adapter, pid, config)
    assert entry['executable'] is False and 'predictor_runtime' in entry['unavailable_reason']
AA3_SITE = {'A': 'ALA', 'G': 'GLY', 'L': 'LEU', 'K': 'LYS', 'E': 'GLU', 'S': 'SER', 'V': 'VAL', 'W': 'TRP'}

def _site_lines(chain, sequence, start, serial, x0):
    out = []
    for (i, aa) in enumerate(sequence):
        for (j, atom) in enumerate(('N', 'CA', 'C', 'O')):
            out.append('ATOM  %5d  %-3s %3s %1s%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s' % (serial, atom, AA3_SITE[aa], chain, start + i, x0 + 3.8 * i + 0.3 * j, 0.5 * j, 0.0, atom[0]))
            serial += 1
    return (out, serial)

def _site_case(tmp_path, *, design_target='A', design_start=480):
    """Campaign target chain E numbered from 480; a design whose target chain may be renamed/renumbered."""
    (target_sequence, binder_sequence) = ('AGLKESVWAGLKE', 'WVSEKLGAWVSEK')
    (lines, serial) = _site_lines('E', target_sequence, 480, 1, 0.0)
    target = tmp_path / 'target.pdb'
    target.write_text('\n'.join(lines + ['END']) + '\n')
    (lines, serial) = _site_lines(design_target, target_sequence, design_start, 1, 0.0)
    (binder, _) = _site_lines('B' if design_target != 'B' else 'C', binder_sequence, 1, serial, 6.0)
    design = tmp_path / 'design.pdb'
    design.write_text('\n'.join(lines + ['TER'] + binder + ['END']) + '\n')
    return (target, design)

@pytest.mark.parametrize('design_target,design_start,expected', [('A', 480, ('A485',)), ('A', 1, ('A6',)), ('E', 480, ('E485',))])
def test_campaign_hotspots_reach_the_design_frame(tmp_path, monkeypatch, design_target, design_start, expected):
    from trex.af2_chain_identity import resolve_prediction_chains, resolve_target_residue_numbering
    from trex.execution import result_processing
    from trex.schemas import ActionCandidate, TargetConstraint
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (target_pdb, design) = _site_case(tmp_path, design_target=design_target, design_start=design_start)
    candidate = ActionCandidate(candidate_id='c', parent_result_id='p', method_family='structure_refilter', config_delta={}, hypothesis_refs=[])
    ctx = result_processing._build_parser_context(candidate=candidate, target=TargetConstraint('T', 'receptor', hotspots=['E485'], chain_ids=['E']), tick_id='t', parent_pdb_path=str(design), parent_result_id='p', target_chains_csv=design_target, binder_chain='B', parent_method_family='esmfold2_design', artifact_archive_dir='', target_pdb_path=str(target_pdb), runtime_bucket_id='site_fixture_af2')
    assert ctx.hotspots == expected
    report = {'input_pdb': str(design), 'target_chain': design_target, 'binder_chain': 'B'}
    chain_map = resolve_prediction_chains(report, design, report_dir=tmp_path)
    numbering = resolve_target_residue_numbering(report, design, report_dir=tmp_path, chain_map=chain_map)
    assert all((token in numbering for token in ctx.hotspots))

def test_unverifiable_or_ambiguous_chains_are_explicitly_unresolved(tmp_path, monkeypatch):
    from trex.execution.result_processing import design_frame_hotspots
    (target_pdb, design) = _site_case(tmp_path)
    assert design_frame_hotspots(('E999',), target_pdb=target_pdb, design_pdb=design, design_target_chains=['A']) == (('unresolved:E999',), {'E999': 'unresolved:E999'})
    assert design_frame_hotspots(('E485',), target_pdb=target_pdb, design_pdb=tmp_path / 'missing.pdb', design_target_chains=['A']) == (('unresolved:E485',), {'E485': 'unresolved:E485'})
    assert design_frame_hotspots(('E485',), target_pdb=target_pdb, design_pdb=design, design_target_chains=['A']) == (('A485',), {'E485': 'A485'})

def test_site_diagnostic_resolves_through_the_unchanged_parser(tmp_path, monkeypatch):
    import shutil
    from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
    from trex.schemas import ActionCandidate, TargetConstraint
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_AF2_HOTSPOTS', raising=False)
    (target_pdb, design) = _site_case(tmp_path)
    out = tmp_path / 'af2_out'
    out.mkdir()
    shutil.copy(design, out / 'pred.pdb')
    (out / 'af2_refilter_result.json').write_text(json.dumps({'input_pdb': str(design), 'target_chain': 'A', 'binder_chain': 'B', 'metrics': {'plddt': 0.9, 'i_pae': 0.2, 'binder_scrmsd_ca': 1.0, 'predicted_pdb': 'pred.pdb'}}))
    candidate = ActionCandidate(candidate_id='c', parent_result_id='p', method_family='structure_refilter', config_delta={}, hypothesis_refs=[])
    request = WorkerOutputRequest(candidate=candidate, requested_output_directory=out, target=TargetConstraint('T', 'receptor', hotspots=['E485'], chain_ids=['E']), tick_id='t', target_pdb_path=str(target_pdb), parent_pdb_path=str(design), parent_result_id='p', target_chains_csv='A', binder_chain='B', runtime_bucket_id='site_fixture_af2')
    row = process_worker_output(request).result_records[0]
    assert not row.bins['af2_site_status'].startswith('unresolved')
    assert json.loads(row.bins['af2_site_distances_A']).keys() == {'A485'}
    assert json.loads(row.bins['af2_site_hotspot_map']) == {'E485': 'A485'}
    legacy = process_worker_output(WorkerOutputRequest(**{**request.__dict__, 'target_pdb_path': ''}))
    assert legacy.result_records[0].bins['af2_site_status'].startswith('unresolved')
