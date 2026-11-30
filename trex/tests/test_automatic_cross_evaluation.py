"""Synthetic software contracts only; no native predictor/provider qualification."""
import copy
import hashlib
from dataclasses import replace

import pytest

pass

from trex.identity import digest
from trex.observations import automatic, ledger
from trex.tests.fixtures.automatic_observations import positive, obs, campaign, bridge  # noqa: F401
from trex.tests.fixtures.observations_request_lifecycle import qualify, reproject, admit, item, ref_of, RUNTIME

from trex.tests.fixtures.automatic_cross_evaluation import FAST, BOLTZ, POLICY, dual  # noqa: F401


def run(dual, seconds=3600):
    adapter, evidence, row = dual
    return automatic.ensure(adapter, evidence, [row], remaining_wall_h=seconds / 3600)


def test_dual_admission_no_subcap_credit_or_duplicate_on_resume(dual):
    adapter, evidence, row = dual
    before = adapter.ledger.read()
    run(dual)
    state = adapter.ledger.read()
    rows = list(ledger.records(state).values())
    assert {r['protocol_id'] for r in rows} == {FAST['protocol_id'], BOLTZ['protocol_id']}
    assert all(r['barrier_contract'] == 'advisory_non_blocking' and not r['canonical_primary'] for r in rows)
    assert state['obligations'] == before['obligations']
    assert len(adapter.observation_candidates()) == 2
    assert automatic.summary(state, POLICY)['max_gpu_h'] is None
    # No subcap applies: these reservations exceed a 5% cap (0.5 GPU-h in this fixture).
    assert automatic.usage(state)['reserved_gpu_h'] == pytest.approx(2 / 3)
    assert state['automatic_observation']['policy'] == POLICY
    renamed = replace(row, bins={**row.bins, 'foldseek_su': 'renamed'})
    automatic.ensure(adapter, evidence, [renamed], remaining_wall_h=1)
    assert len(ledger.records(adapter.ledger.read())) == 2
    assert adapter.ledger.read()['automatic_observation']['last_review']['status_counts'] == {'covered': 2}


def test_missing_first_protocol_does_not_suppress_second(dual):
    adapter, _, _ = dual
    adapter.config['automatic_observation']['observations'].reverse()
    del adapter.config['campaign']['observation_protocols'][BOLTZ['protocol_id']]['qualification_receipt']
    run(dual)
    rows = list(ledger.records(adapter.ledger.read()).values())
    assert len(rows) == 1 and rows[0]['protocol_id'] == FAST['protocol_id']
    assert adapter.ledger.read()['automatic_observation']['last_review']['status_counts'] == {
        'observation_unavailable': 1, 'admitted': 1}


def test_reused_manual_superset_is_not_charged_twice(dual):
    adapter, evidence, _ = dual
    admit(adapter, evidence, [item(ref_of(evidence, 'L1'))], 'manual', 'manual-decision')
    run(dual)
    state = adapter.ledger.read()
    assert len(ledger.records(state)) == 2
    entries = state['automatic_observation']['representatives']['L1']['observations']
    assert sum(entry['created'] for entry in entries.values()) == 1
    assert automatic.usage(state)['reserved_gpu_h'] == pytest.approx(1 / 3)


def test_deadline_is_local_deferral(dual):
    adapter, _, _ = dual
    before = adapter.ledger.read()
    run(dual, seconds=1)
    after = adapter.ledger.read()
    assert not ledger.records(after)
    assert before['obligations'] == after['obligations']
    assert after['automatic_observation']['last_review']['status_counts'] == {'deadline': 2}


def test_second_sample_budget_failure_preserves_first(dual):
    adapter, _, _ = dual
    adapter.ledger._mutate('fixture_overall_budget', {}, lambda state: state.update(total_gpu_h=.5))
    run(dual)
    state = adapter.ledger.read()
    assert len(ledger.records(state)) == 1
    assert state['automatic_observation']['last_review']['status_counts'] == {'admitted': 1, 'campaign_budget': 1}


def test_v2_policy_change_is_rejected_on_resume(dual):
    adapter, _, _ = dual
    run(dual)
    adapter.config['automatic_observation']['observations'][0]['seed'] = 1
    with pytest.raises(ValueError, match='changed on resume'):
        run(dual)


def test_both_role_views_show_explicit_samples_and_missing_subcap(dual):
    from trex.decision_context import core_view, prompt_view
    adapter, evidence, _ = dual
    run(dual)
    context = reproject(adapter, evidence).task_context
    for supervisor in (False, True):
        view = core_view(prompt_view(context), supervisor=supervisor)
        policy = view['advisory_observations']['automatic_policy']
        assert policy['observations'] == [
            {**item, 'protocol_id': (item['protocol_id'])} for item in (FAST, BOLTZ)]
        assert policy['max_gpu_h'] is None
        assert view['observation_protocols'][(BOLTZ['protocol_id'])]['executable']


@pytest.mark.parametrize('change', ['bool_seed', 'duplicate', 'wrong_model', 'bool_cap', 'unknown_key', 'empty'])
def test_malformed_v2_policy_rejected(change):
    value = copy.deepcopy(POLICY)
    if change == 'bool_seed':
        value['observations'][0]['seed'] = True
    elif change == 'duplicate':
        value['observations'].append(copy.deepcopy(FAST))
    elif change == 'wrong_model':
        value['observations'][1]['model'] = FAST['model']
    elif change == 'bool_cap':
        value['max_gpu_fraction'] = True
    elif change == 'unknown_key':
        value['extra'] = 1
    else:
        value['observations'] = []
    with pytest.raises(ValueError):
        automatic.AutomaticObservationPolicy.parse(value)


def test_each_sample_must_be_within_frozen_qualified_plan(dual):
    adapter, _, _ = dual
    configured = adapter.config['campaign']['observation_protocols']
    automatic.validate_binding(POLICY, configured)
    value = copy.deepcopy(POLICY)
    value['observations'][1]['seed'] = 1
    with pytest.raises(ValueError, match='outside'):
        automatic.validate_binding(value, configured)


def test_generic_boltz_declaration_preserves_native_algorithm_and_uses_prepared_chains():
    from trex.observations import protocols
    generic = protocols.spec('boltz2_complex_prediction')
    assert BOLTZ['protocol_id'] == 'boltz2_complex_prediction'
    assert generic['chain_policy'] == 'prepared_chain_identity_v1'
    assert generic['campaign_observation_profile'] == 'canonical_af2_binder_aligned'
    assert generic['pose_policy'] is None and generic['strict_or_SU'] is False
    assert 'boltz2_complex_prediction' in protocols.registered()


def test_explicit_full_fast_and_boltz_need_no_prior_su(dual):
    adapter, evidence, _ = dual
    # The native fixture row r has no SU; this is an explicit operational request,
    # not a claim that a provider will autonomously choose these observations.
    requested = [item(ref_of(evidence), rid='esm'),
                 item(ref_of(evidence), pid=BOLTZ['protocol_id'], rid='boltz')]
    response = admit(adapter, evidence, requested, 'manual-before-su', 'manual-before-su')
    assert response['created'] == 2
    rows = list(ledger.records(adapter.ledger.read()).values())
    assert {tuple(r['frozen_input']['sample_models']) for r in rows} == {
        ('esmfold2_full', 'esmfold2_fast'), ('boltz2',)}


PROTENIX = {'protocol_id': 'protenix_complex_prediction', 'model': 'protenix-v2', 'seed': 101}


@pytest.fixture
def fast_protenix(positive, tmp_path, monkeypatch):
    adapter, evidence, row = positive
    adapter.observation_profile = 'canonical_af2_binder_aligned'  # synthetic routing, not native qualification
    msa = tmp_path / 'fixture.a3m'; msa.write_text('>query\nAGC\n')
    def fake_runtime(value, seq, models, **kw):
        return {'target_msas': {hashlib.sha256(s.encode()).hexdigest(): str(msa) for _, s in seq['chains'][:-1]}}
    monkeypatch.setattr('trex.observations.protenix.validate_runtime', fake_runtime)
    adapter.config['campaign']['observation_protocols'][PROTENIX['protocol_id']] = {
        **qualify(adapter, tmp_path, PROTENIX['protocol_id'], runtime_identity=RUNTIME, predictor_runtime={}),
        'sample_models': ['protenix-v2', 'protenix_mini_default_v0.5.0'], 'sample_seeds': [101], 'attempt_cap_s': 600}
    adapter.config['automatic_observation'] = {'profile': 'new_su_cross_model_checks',
        'observations': [FAST, PROTENIX], 'max_gpu_fraction': None}
    return adapter, reproject(adapter, evidence), row


def test_approved_fast_protenix_pair_is_two_observations_not_six_molecules(fast_protenix):
    adapter, evidence, row = fast_protenix
    before = copy.deepcopy(adapter.ledger.read()['obligations'])
    run(fast_protenix)
    state = adapter.ledger.read()
    observations = list(ledger.records(state).values())
    assert len(observations) == 2 and state['obligations'] == before
    assert {o['protocol_id'] for o in observations} == {FAST['protocol_id'], PROTENIX['protocol_id']}
    px = next(o for o in observations if o['protocol_id'] == PROTENIX['protocol_id'])
    assert px['frozen_input']['sample_models'] == ['protenix-v2']
    assert px['frozen_input']['sample_seeds'] == [101]
    assert not px['canonical_primary'] and not px['strict_or_SU']
    automatic.ensure(adapter, reproject(adapter, evidence), [replace(row, bins={**row.bins, 'foldseek_su': 'renamed'})],
                     remaining_wall_h=1)
    assert len(ledger.records(adapter.ledger.read())) == 2


def test_automatic_protenix_reuses_manual_ensemble_and_preserves_optional_mini(fast_protenix):
    from trex.decision_context import core_view, prompt_view
    adapter, evidence, _ = fast_protenix
    admit(adapter, evidence, [item(ref_of(evidence, 'L1'), pid=PROTENIX['protocol_id'])], 'manual', 'manual-protenix')
    run(fast_protenix)
    assert len(ledger.records(adapter.ledger.read())) == 2
    assert sum(row['created'] for row in adapter.ledger.read()['automatic_observation']['representatives']['L1']['observations'].values()) == 1
    for supervisor in (False, True):
        view = core_view(prompt_view(reproject(adapter, evidence).task_context), supervisor=supervisor)
        card = view['observation_protocols'][(PROTENIX['protocol_id'])]['observation_card']
        assert card['sample_plan']['predictions_per_attempt'] == 10
        assert card['sample_plan']['samples_per_seed'] == 5
