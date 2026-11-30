"""CPU execution contracts; synthetic positive SU, not native/provider qualification."""
import copy
import json
from dataclasses import replace

import pytest

pass

from trex.identity import RecordRef, digest
from trex.evaluation_policy import record_binding
from trex.schemas import ResultRecord, to_jsonable
from trex.observations import automatic, ledger, requests
from trex.execution import campaign_runtime as runtime
from trex.tests.fixtures.observations_request_lifecycle import (obs, campaign, bridge, reproject, ref_of, item, admit)  # noqa: F401

from trex.tests.fixtures.automatic_observations import POLICY, positive  # noqa: F401


def run(positive, **kw):
    adapter, evidence, row = positive
    return automatic.ensure(adapter, evidence, [row], remaining_wall_h=kw.get('remaining_wall_h', 1))


def test_positive_trigger_reuses_outbox_and_survives_cluster_rename(positive):
    adapter, evidence, row = positive
    assert run(positive)
    state = adapter.ledger.read()
    record = next(iter(ledger.records(state).values()))
    assert record['frozen_input']['sample_models'] == ['esmfold2_fast']
    assert record['frozen_input']['sample_seeds'] == [0]
    assert record['barrier_contract'] == 'advisory_non_blocking'
    assert record['canonical_primary'] is False
    assert len(adapter.observation_candidates()) == 1
    # Same persisted ledger with newly constructed identity, as on resume.
    renamed = replace(row, bins={**row.bins, 'foldseek_su': 'new-cluster-name'})
    automatic.ensure(adapter, evidence, [renamed], remaining_wall_h=1)
    assert len(ledger.records(adapter.ledger.read())) == 1
    assert adapter.ledger.read()['automatic_observation']['last_review']['status_counts'] == {'covered': 1}
    assert automatic.summary(state, POLICY)['reserved_gpu_h'] == pytest.approx(1/3)


@pytest.mark.parametrize('change', ['near_miss', 'pending', 'nonprimary', 'missing_cluster', 'cluster_failure'])
def test_only_completed_clustered_canonical_strict_triggers(positive, change):
    adapter, evidence, row = positive
    if change == 'near_miss':
        row = replace(row, metrics={**row.metrics, 'pLDDT': 89.}, bins={**row.bins, 'canonical_evaluation_class': 'valid_nonstrict'})
    elif change == 'pending':
        row = replace(row, bins={**row.bins, 'evaluation_status': 'pending'})
    elif change == 'nonprimary':
        row = replace(row, bins={**row.bins, 'canonical_primary': 'false'})
    elif change == 'missing_cluster':
        row = replace(row, bins={k:v for k,v in row.bins.items() if k != 'foldseek_su'})
    else:
        evidence = replace(evidence, foldseek_su_status='failed')
    automatic.ensure(adapter, evidence, [row], remaining_wall_h=1)
    assert ledger.records(adapter.ledger.read()) == {}


@pytest.mark.parametrize('fraction,seconds,reason', [(.001,3600,'automatic_budget'), (.05,1,'deadline')])
def test_budget_and_deadline_defer_only_automatic(positive, fraction, seconds, reason):
    adapter, evidence, row = positive
    adapter.config['automatic_observation']['max_gpu_fraction'] = fraction
    before = adapter.ledger.read()
    automatic.ensure(adapter, evidence, [row], remaining_wall_h=seconds/3600)
    after = adapter.ledger.read()
    assert ledger.records(after) == {}
    assert after['obligations'] == before['obligations']
    assert after['automatic_observation']['last_review']['status_counts'] == {reason: 1}


def test_superset_request_is_reused_without_auto_spend(positive):
    adapter, evidence, row = positive
    admit(adapter, evidence, [item(ref_of(evidence, 'L1'))], 'manual', 'manual-decision')
    assert len(ledger.records(adapter.ledger.read())) == 1
    run(positive)
    state = adapter.ledger.read()
    assert len(ledger.records(state)) == 1
    chosen = state['automatic_observation']['representatives']['L1']
    assert chosen['created'] is False
    assert automatic.usage(state) == {'spent_gpu_h': 0, 'reserved_gpu_h': 0}


def test_retry_cost_is_reserved_then_settled_and_incomplete_is_not_retried_by_cluster(positive):
    adapter, evidence, row = positive
    run(positive)
    oid = next(iter(ledger.records(adapter.ledger.read())))
    ledger.claim(adapter.ledger, oid, token='attempt1')
    ledger.finish(adapter.ledger, oid, token='attempt1', cumulative_gpu_h=.1,
                  failure_reason='fixture', failure_class='timeout')
    value = automatic.usage(adapter.ledger.read())
    assert value['spent_gpu_h'] == pytest.approx(.1)
    assert value['reserved_gpu_h'] == pytest.approx(1/6)
    ledger.claim(adapter.ledger, oid, token='attempt2')
    ledger.finish(adapter.ledger, oid, token='attempt2', cumulative_gpu_h=.1,
                  failure_reason='fixture', failure_class='timeout')
    run(positive)
    state = adapter.ledger.read()
    assert ledger.records(state)[oid]['status'] == 'incomplete'
    assert adapter.observation_candidates() == []
    assert automatic.usage(state)['spent_gpu_h'] == pytest.approx(.2)


def test_policy_cannot_change_on_resume(positive):
    adapter, _, _ = positive
    run(positive)
    adapter.config['automatic_observation']['max_gpu_fraction'] = .1
    with pytest.raises(ValueError, match='changed on resume'):
        run(positive)


def test_manual_fast_subset_identity_and_out_of_scope_samples(positive):
    adapter, evidence, _ = positive
    small = item(ref_of(evidence, 'L1'), sample_models=['esmfold2_fast'], sample_seeds=[0])
    requests.validate_items([small])
    admit(adapter, evidence, [small], 'small', 'd-small')
    run(positive)
    assert len(ledger.records(adapter.ledger.read())) == 1
    from trex.execution.control_actions import ActionRejected
    with pytest.raises(ActionRejected):
        admit(adapter, reproject(adapter, evidence), [{**small, 'sample_seeds': [4]}], 'bad', 'd-bad')


@pytest.mark.parametrize('field,value', [('sample_models', 4), ('sample_seeds', [True]),
                                       ('sample_models', []), ('sample_seeds', [0,0])])
def test_malformed_sample_selection_rejected(field, value):
    with pytest.raises(ValueError):
        requests.validate_items([item(RecordRef('a','result','r',digest('r')).to_dict(), **{field:value})])


def test_both_role_views_retain_automatic_budget_and_sample_choices(positive):
    from trex.decision_context import prompt_view, core_view
    adapter, evidence, _ = positive
    run(positive)
    context = reproject(adapter, evidence).task_context
    for supervisor in (False, True):
        shown = core_view(prompt_view(context), supervisor=supervisor)
        auto = shown['advisory_observations']['automatic_policy']
        assert auto['model'] == 'esmfold2_fast' and auto['max_gpu_h'] == .5
        assert shown['observation_protocols'][(POLICY['protocol_id'])]['observation_card']['sample_plan']['models'] == ['esmfold2_full','esmfold2_fast']


def test_release_yaml_disables_automatic_observations_and_reserves_one_af2():
    """The released CD45 example has no automatic cross-prediction observations; the LLM may still
    request them, and the code is an opt-in."""
    from pathlib import Path
    import yaml
    from trex.campaign.execution_policy import ExecutionConfig
    value = yaml.safe_load((Path(__file__).parents[2] / 'examples/publication_campaign/campaign.yaml').read_text())
    execution = ExecutionConfig.parse(value['execution'])
    assert execution.evaluation_tranche_size == 1
    assert execution.automatic_observation is None
    assert automatic.AutomaticObservationPolicy.parse(execution.automatic_observation) is None


def test_default_disabled_has_no_ledger_mutation(positive):
    adapter, _, _ = positive
    adapter.config.pop('automatic_observation')
    before = adapter.ledger.read()
    assert run(positive) is False
    assert adapter.ledger.read() == before


def test_unqualified_protocol_is_a_local_deferral(positive):
    adapter, _, _ = positive
    adapter.config['campaign']['observation_protocols'][POLICY['protocol_id']].pop('qualification_receipt')
    run(positive)
    assert not ledger.records(adapter.ledger.read())
    assert adapter.ledger.read()['automatic_observation']['last_review']['status_counts'] == {'observation_unavailable': 1}


def test_policy_binding_cannot_expand_qualified_samples():
    with pytest.raises(ValueError, match='qualified protocol'):
        automatic.validate_binding(POLICY, {})
    with pytest.raises(ValueError, match='outside'):
        automatic.validate_binding(POLICY, {POLICY['protocol_id']: {'sample_models':['esmfold2_full'], 'sample_seeds':[0]}})


def test_stop_prevents_automatic_observation(positive):
    adapter, _, _ = positive
    adapter.ledger._mutate('fixture_stop', {}, lambda state: state.update(scientific_stop_requested=True))
    run(positive)
    assert not ledger.records(adapter.ledger.read())


def test_overrun_is_counted_and_prevents_new_auto_commitments(positive):
    adapter, _, _ = positive
    run(positive)
    oid = next(iter(ledger.records(adapter.ledger.read())))
    ledger.claim(adapter.ledger, oid, token='overrun')
    ledger.finish(adapter.ledger, oid, token='overrun', cumulative_gpu_h=.6,
                  failure_reason='fixture teardown overrun', failure_class='input_invalid')
    assert automatic.usage(adapter.ledger.read()) == {'spent_gpu_h': .6, 'reserved_gpu_h': 0.}
    assert automatic.summary(adapter.ledger.read(), POLICY)['max_gpu_h'] == .5
    # Existing worker overrun is explicit; it is never hidden to fit the cap.
    run(positive)
    assert len(ledger.records(adapter.ledger.read())) == 1


def test_multiple_members_and_cluster_merge_do_not_create_duplicate_observations(positive):
    adapter, evidence, row = positive
    second = replace(row, result_id='L2', bins={**row.bins, 'foldseek_su': 'cluster-B'})
    # An unadmitted/unmeasured row may not trigger even with synthetic cluster/metrics.
    automatic.ensure(adapter, evidence, [row, second], remaining_wall_h=1)
    assert len(ledger.records(adapter.ledger.read())) == 1
    merged = replace(second, bins={**second.bins, 'foldseek_su': 'cluster-A'})
    automatic.ensure(adapter, evidence, [merged, row], remaining_wall_h=1)
    assert len(ledger.records(adapter.ledger.read())) == 1


def test_subset_does_not_satisfy_a_different_sample_plan_question(positive):
    from types import SimpleNamespace
    from trex.observations.ingest import question_receipts
    adapter, evidence, _ = positive
    narrow = item(ref_of(evidence,'L1'), sample_models=['esmfold2_fast'], sample_seeds=[0])
    full = item(ref_of(evidence,'L1'))
    assert requests._alias(narrow) != requests._alias(full)
    admit(adapter, evidence, [narrow], 'narrow', 'd-narrow')
    assert question_receipts(adapter, SimpleNamespace(requested_observations=[full])) == []
    assert question_receipts(adapter, SimpleNamespace(requested_observations=[narrow]))[0]['status'] == 'incomplete'
