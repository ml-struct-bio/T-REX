"""Current method identities preserve historical keys and canonical cost/SU credit."""
from unittest.mock import patch
from copy import deepcopy
from dataclasses import fields, replace
import hashlib
import json
import pytest
from trex.evidence.route_identity import _route_identity_for_record, candidate_route_component_key, canonical_config_signature, family_defaults, route_component_key
from trex.evidence.route_ledger import build, candidate_history, candidate_route_id, ledger_row, view
from trex.evidence_reducer import ReducerConfig, StateClassifierConfig, _recipe_identity_context, _recipe_signature, build_route_values, build_strategy_feedback
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION, PARENT_MODEL_REFOLD
from trex.schemas import ActionCandidate, ResultRecord

from trex.tests.fixtures.operator_free_route_identity import candidate, result  # noqa: F401


CAMPAIGN_PROFILE = 'canonical_af2_binder_aligned'  # structural_campaign_profile's observation


def observed_route(canonical=None):
    gen = candidate(config={'nsteps': 60})
    scorer = candidate('score', 'structure_refilter', parent='design', role=CANONICAL_SCORE_CONVERSION)
    records = [result('design'), result('score1', 'structure_refilter', 0.5, source='design', su='one_SU', canonical=canonical), result('score2', 'structure_refilter', 0.5, source='design', su='one_SU', canonical=canonical)]
    spawning = {'design': gen, 'score1': scorer, 'score2': scorer}
    return (gen, records, spawning)

def test_new_component_has_no_operator_and_is_not_a_legacy_default():
    current = candidate(config={'nsteps': 60})
    assert not hasattr(current, 'operator_id')
    key = candidate_route_component_key(current)
    assert key.startswith('recorded:rfd4_proteina:')
    assert 'rfd4_proteina_default' not in key
    assert key != route_component_key(current.method_family, current.config_delta, source_recorded=False)



@pytest.mark.usefixtures('structural_campaign_profile')
def test_native_and_canonical_records_share_one_route_and_credit_all_cost_once():
    (gen, records, spawning) = observed_route(CAMPAIGN_PROFILE)
    by_id = {r.result_id: r for r in records}
    identities = [_route_identity_for_record(r, by_result_id=by_id, spawning_actions=spawning) for r in records]
    assert len({i['strategy_key'] for i in identities}) == 1
    assert identities[0]['operator_id'] == None
    data = build(records, spawning, {gen.candidate_id: gen}, {})
    ledger = data['route_ledger']
    assert len(ledger['routes']) == 1
    row = ledger_row(ledger, next(iter(ledger['routes'])))
    assert row['operator_id'] == None
    assert row['native_gpu_h'] == 2.0
    assert row['canonical_evaluation_gpu_h'] == 1.0
    assert row['strict_rows'] == 2
    assert row['owned_su'] == 1
    from trex.evidence.route_views import family_accounting
    family = family_accounting(data)[gen.method_family]
    assert family['owned_su'] == 1
    assert family['su_per_route_gpu_h'] == pytest.approx(1 / 3)

def test_shared_signature_uses_family_config_and_source_presence():
    config={'nsteps':60}
    recorded=_recipe_signature(config,family='rfd4_proteina')
    orphan=_recipe_signature(config,family='rfd4_proteina',source_recorded=False)
    assert recorded != orphan

def test_exact_input_ledger_scope_does_not_fragment_broader_strategy_or_recipe():
    parents = [result('parent_A'), result('parent_B')]
    roots = [candidate('root_A', config={'nsteps': 60}), candidate('root_B', config={'nsteps': 60})]
    actions = [candidate('mp_A', 'proteinmpnn_redesign', {'sampling_temp': 0.1}, 'parent_A'), candidate('mp_B', 'proteinmpnn_redesign', {'sampling_temp': 0.1}, 'parent_B')]
    outputs = [result('child_A', 'proteinmpnn_redesign'), result('child_B', 'proteinmpnn_redesign')]
    spawning = {p.result_id: c for (p, c) in zip(parents, roots)}
    spawning.update({r.result_id: c for (r, c) in zip(outputs, actions)})
    by_id = {r.result_id: r for r in parents + outputs}
    identities = [_route_identity_for_record(r, by_result_id=by_id, spawning_actions=spawning) for r in outputs]
    assert candidate_route_id(actions[0]) != candidate_route_id(actions[1])
    assert identities[0]['strategy_key'] == identities[1]['strategy_key']
    assert identities[0]['parent_strategy_key'] == identities[1]['parent_strategy_key']
    signatures = [_recipe_signature(c.config_delta, family=c.method_family) for c in actions]
    assert signatures[0] == signatures[1]

def test_unknown_source_is_not_a_made_up_operator_or_a_modern_candidate():
    orphan = result('orphan')
    info = _route_identity_for_record(orphan, by_result_id={orphan.result_id: orphan}, spawning_actions={})
    assert info['operator_id'] is None
    assert info['strategy_key'].startswith('route::unrecorded:')
    assert info['strategy_key'] != 'route::' + candidate_route_component_key(candidate())

def test_actual_af2_action_roles_remain_distinct_without_operator_labels():
    canonical = candidate('primary', 'structure_refilter', role=CANONICAL_SCORE_CONVERSION)
    advisory = candidate('advisory', 'structure_refilter', role=PARENT_MODEL_REFOLD)
    assert candidate_route_component_key(canonical) != candidate_route_component_key(advisory)
    assert candidate_route_id(canonical) != candidate_route_id(advisory)

@pytest.mark.usefixtures('structural_campaign_profile')
def test_distinct_current_routes_do_not_double_count_a_shared_su():
    first_action=candidate('first',config={'nsteps':60})
    second_action=candidate('second',config={'nsteps':40})
    first,second=result('first_design'),result('second_design')
    s1=result('score_first','structure_refilter',.5,source=first.result_id,su='shared',canonical=CAMPAIGN_PROFILE)
    s2=result('score_second','structure_refilter',.5,source=second.result_id,su='shared',canonical=CAMPAIGN_PROFILE)
    canonical=candidate('canonical','structure_refilter',role=CANONICAL_SCORE_CONVERSION)
    spawning={first.result_id:first_action,second.result_id:second_action,s1.result_id:canonical,s2.result_id:canonical}
    data=build([first,second,s1,s2],spawning,{'first':first_action,'second':second_action},{})
    ledger=data['route_ledger'];rows=[ledger_row(ledger,rid) for rid in ledger['routes']]
    assert len(rows)==2
    assert sum(row['owned_su'] for row in rows)==1
    assert sum(row['native_gpu_h']+row['canonical_evaluation_gpu_h'] for row in rows)==5
    assert {row['operator_id'] for row in rows}=={None}

@pytest.mark.usefixtures('structural_campaign_profile')
def test_route_summaries_and_feedback_keep_costs_and_honest_operator_values():
    (_, records, spawning) = observed_route(CAMPAIGN_PROFILE)
    rows = build_route_values(records, records, spawning, cfg=StateClassifierConfig())
    routes = [row for row in rows if row.scope == 'route']
    assert len(routes) == 1
    assert routes[0].operator_id == None
    assert routes[0].route_gpu_h == 3.0
    assert routes[0].new_su == 1
    assert routes[0].new_su_per_route_gpu_h == pytest.approx(1 / 3)
    assert all((row.operator_id is None for row in rows if row.scope == 'family'))
    feedback = build_strategy_feedback(records, spawning, ReducerConfig())
    assert len(feedback) == 1
    assert 'operator_id' not in feedback[0]
    assert feedback[0]['gpu_h'] == 3.0 and feedback[0]['strict_su'] == 1
    assert feedback[0]['feedback_scope'] == 'exact_route_method_config'
    assert 'operator_identity' not in feedback[0] and 'action_refilter_role' not in feedback[0]

def test_llm_route_view_hides_absent_operator_without_mutating_archived_ledger():
    (gen,records,spawning)=observed_route()
    ledger=build(records,spawning,{gen.candidate_id:gen},{})['route_ledger']
    before=deepcopy(ledger)
    assert 'operator_id' not in view(ledger,100)['columns']
    assert 'operator_id' not in candidate_history(gen,ledger)['row']
    assert ledger==before and 'operator_id' in ledger['columns']

def test_implicit_advisory_role_has_the_same_identity_as_explicit_parent_refold(monkeypatch):
    implicit = candidate('ordinary_refilter', 'structure_refilter')
    explicit = replace(implicit, refilter_role=PARENT_MODEL_REFOLD)
    canonical = replace(implicit, refilter_role=CANONICAL_SCORE_CONVERSION)
    assert candidate_route_component_key(implicit) == candidate_route_component_key(explicit)
    assert candidate_route_id(implicit) == candidate_route_id(explicit)
    assert candidate_route_component_key(implicit) != candidate_route_component_key(canonical)
    record = result('advisory_record', 'structure_refilter')
    contexts = [_recipe_identity_context(record, by_result_id={record.result_id: record}, spawning_actions={record.result_id: action}) for action in (implicit, explicit)]
    assert contexts[0] == contexts[1]
    assert contexts[0]['refilter_role'] == PARENT_MODEL_REFOLD
