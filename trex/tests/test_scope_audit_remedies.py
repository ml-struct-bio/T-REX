"""Scope boundaries of the original T-REX method: roots, priors, comparators, activation, defaults.

Not native qualification.
"""
from trex.candidate_comparisons import local_baseline_id
import copy
import json
from dataclasses import replace
import pytest
from trex import campaign_contract, planner, supervisor
from trex.archive import Archive
from trex.backends.complexa import bounded_complexa_config, build_complexa_overrides
from trex.cross_campaign_memory import cross_campaign_memory_for_prompt
from trex.decision_context import prompt_view
from trex.evidence_selection import select_examples
from trex.evaluation_policy import record_binding
from trex.execution import campaign_runtime as runtime, production
from trex.identity import RecordRef, digest
from trex.prompt_catalog import runtime_prompt_metadata
from trex.schemas import HypothesisCard, ResultRecord
from trex.tests.fixtures.campaign_control import campaign, bridge, card
from trex.tests.fixtures.production_activation import activation
from trex.tests.fixtures.planner_reply import planner_reply

def test_old_strict_root_survives_high_iptm_recent_nonstrict(campaign):
    (_, evidence) = campaign
    ctx = copy.deepcopy(evidence.task_context)
    base = ctx['input_rows'][0]
    rows = []
    for i in range(33):
        strict = i == 0
        row = copy.deepcopy(base)
        row['ref'] = {**base['ref'], 'local_id': str(i), 'row_sha256': f'{i:064x}'}
        row['metrics'] = {'pLDDT': 95.0 if strict else 65.0, 'iPAE': 0.1 if strict else 0.8, 'binder_scRMSD': 1.0 if strict else 7.0, 'iptm': 0.7 if strict else 0.99}
        row['bins'] = {'canonical_evaluation_class': 'strict' if strict else 'valid_nonstrict', 'observation_profile': 'canonical_af2_target_aligned', 'canonical_primary': True, 'evaluation_status': 'complete', 'root_ref': 'root_A' if strict else 'root_B'}
        rows.append(row)
    ctx.update(input_rows=rows, detail_refs=[r['ref'] for r in rows], parent_supply={'parents': []}, active_question_memory=[], decision_episode_memory=[])
    shown = prompt_view(ctx)['input_rows']
    assert len(shown) == 16
    assert {'0', '32'} <= {r['ref']['local_id'] for r in shown}
    assert {r['bins']['root_ref'] for r in shown} == {'root_A', 'root_B'}
    rows[0]['bins']['observation_profile'] = 'native_af2'
    (_, reasons, receipt) = select_examples(rows, dependencies=set(), admitted=set(), limit=16)
    assert 'canonical_strict_root_example' not in reasons.values()
    assert receipt['native_canonical_numeric_ranking'] is False
    protected = {digest(r['ref']) for r in rows}
    (chosen, _, _) = select_examples(rows, dependencies=protected, admitted=set(), limit=16)
    assert len(chosen) == 33

@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_configured_historical_prior_is_identical_in_roles_and_content_addressed(campaign, tmp_path, monkeypatch, role):
    (_, evidence) = campaign
    path = tmp_path / 'memory.json'
    body = {'schema': 'trex.cross-campaign-memory', 'scope': {'historical_campaign_count': 1}, 'usage_contract': {'legacy_rule': 'DO_NOT_REINJECT_THIS_CONTROLLER_RULE'}, 'stable_core': {'sentinel': 'PRIOR_ONE'}, 'contextual_design_memory': []}
    path.write_text(json.dumps(body))
    monkeypatch.setenv('TREX_CROSS_CAMPAIGN_MEMORY', str(path))
    expected = cross_campaign_memory_for_prompt()
    for build in (planner.build_user_prompt, supervisor.build_user_prompt):
        value = json.loads(build(evidence, [], []))
        assert value['cross_campaign_memory'] == expected
        assert 'DO_NOT_REINJECT_THIS_CONTROLLER_RULE' not in json.dumps(value)
    meta = runtime_prompt_metadata()['cross_campaign_memory']
    assert meta['configured'] and meta['loaded'] and meta['selected_for_prompt']
    assert meta['prompt_projection_sha256'] == digest(expected)
    assert expected['presentation_contract']['instruction_authority'] == 'none'
    assert expected['schema'] == 'trex.cross-campaign-memory'
    assert meta['schema'] == expected['schema']
    assert meta['projection_profile'] == 'advisory_prior'
    assert 'schema_version' not in meta and 'schema_version' not in expected
    from unittest.mock import Mock
    from trex.tests.fixtures.role_dialogue import reply
    decision = {'abstain': True, 'confidence': .7, 'rationale': 'Offline memory delivery check'}
    if role == 'planner':
        decision = planner_reply(**decision)
    else:
        decision.update(mode_mixture={'exploit': 0, 'rescue': 0, 'explore': 1},
                        candidate_decisions=[], actions=[])
    client = Mock()
    client.chat.return_value = reply(decision)
    module = planner if role == 'planner' else supervisor
    monkeypatch.setattr(module, 'create_client', lambda *args, **kwargs: client)
    if role == 'planner':
        output = module.call_planner(evidence, [], [], tick_id_int=1)
    else:
        output = module.call_supervisor(evidence, [], [])
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    sent = json.loads(client.chat.call_args.args[0][0]['content'])
    assert sent['cross_campaign_memory'] == expected
    assert str(path) not in json.dumps(sent['cross_campaign_memory'])
    assert 'DO_NOT_REINJECT_THIS_CONTROLLER_RULE' not in json.dumps(sent)
    body['stable_core']['sentinel'] = 'PRIOR_TWO'
    path.write_text(json.dumps(body))
    changed = cross_campaign_memory_for_prompt()
    assert changed['stable_core']['sentinel'] == 'PRIOR_TWO'
    assert changed['source']['sha256'] != expected['source']['sha256']
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY')
    assert 'cross_campaign_memory' not in json.loads(planner.build_user_prompt(evidence, [], []))

def test_primary_comparator_is_independent_of_support_order_and_execution_parent(campaign):
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id='measured_baseline', metrics={'pLDDT': 60.0},
        bins={**original.bins, **record_binding(adapter.evaluation_policy)}))
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    refs = {r['ref']['local_id']: r['ref'] for r in evidence.task_context['input_rows']}
    value = card(evidence)
    value.update(intent='structural_improvement', comparison_refs=[{'ref': refs[original.result_id]}, {'ref': refs['measured_baseline'], 'primary': True}], proposals=[dict(proposal, execution_parent_ref=refs[original.result_id]) for proposal in value['proposals']])
    campaign_contract.validate_intent(value)
    obj = {'abstain': False, 'confidence': 0.6, 'cards': [value], 'rationale': 'fixture'}
    allowed = planner._allowed_evidence_refs(evidence, []) | {'evidence'}
    assert planner._validate_schema(obj, allowed_evidence_refs=allowed) == (True, '')
    hypothesis = planner._materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    assert local_baseline_id(candidate, archive_id=evidence.task_context['archive_id']) == 'measured_baseline'
    assert candidate.parent_result_id == original.result_id
    assert candidate.intent_contract['primary_comparison_ref'] == refs['measured_baseline']
    adapter.archive.append(hypothesis)
    assert list(Archive(adapter.archive.root).iter_records(HypothesisCard))[-1] == hypothesis
    stale = {**refs[original.result_id], 'row_sha256': 'b' * 64}
    (built, rejected) = campaign_contract.build_with_rejections([replace(hypothesis, comparison_refs=[{'ref': stale}, {'ref': refs['measured_baseline'], 'primary': True}])], evidence)
    assert built == [] and 'Comparison absent' in rejected[0].reason

def test_runtime_activation_ignores_tests_but_preserves_old_receipt_semantics(activation):
    (config, receipt, root, _, freeze) = activation
    path = root / 'trex/tests/test_only.py'
    path.parent.mkdir()
    path.write_text('# fixture\n')
    assert production.validate_activation(config, source_root=root)
    receipt.pop('runtime_source_profile')
    receipt['source_files'] = production.source_files(root, profile='all_sources_v1')
    freeze()
    path.write_text('# changed fixture\n')
    with pytest.raises(ValueError, match='source differs'):
        production.validate_activation(config, source_root=root)

def test_selected_plugin_closure_and_runtime_changes(activation):
    (config, receipt, root, write, freeze) = activation
    for name in ('trex-proteinmpnn', 'unused'):
        p = root / 'plugins' / name / 'adapter.py'
        p.parent.mkdir(parents=True)
        p.write_text('# fixture\n')
    receipt['runtime_plugin_packages'] = ['trex-proteinmpnn']
    receipt['source_files'] = production.source_files(root, plugin_packages=['trex-proteinmpnn'])
    freeze()
    (root / 'plugins/unused/adapter.py').write_text('# unused change\n')
    assert production.validate_activation(config, source_root=root)
    (root / 'plugins/trex-proteinmpnn/adapter.py').write_text('# runtime change\n')
    with pytest.raises(ValueError, match='source differs'):
        production.validate_activation(config, source_root=root)
    receipt['source_files'] = production.source_files(root, plugin_packages=['trex-proteinmpnn'])
    family = next(iter(config['campaign']['capabilities']))
    ref = write('method.json', {'status': 'qualified', 'method_family': family, 'native_sources': {'plugins/unused/adapter.py': 'fixture'}, 'runtime_files': {'fixture': 'fixture'}})
    config['campaign']['capabilities'][family].update(qualification_receipt=ref['path'], qualification_sha256=ref['sha256'])
    freeze()
    with pytest.raises(ValueError, match='outside the reviewed runtime closure'):
        production.validate_activation(config, source_root=root)
    for invalid in ([{}], ['../escape'], ['selected', 'selected']):
        with pytest.raises(ValueError, match='allowlist'):
            production.source_files(root, plugin_packages=invalid)

def test_complexa_native_defaults_and_explicit_batch_are_preserved(monkeypatch, tmp_path):
    monkeypatch.delenv('TREX_COMPLEXA_MAX_BATCH_SIZE', raising=False)
    monkeypatch.delenv('TREX_DESIGN_CONTRACT_PATH', raising=False)
    assert bounded_complexa_config({}) == {}
    requested = {'batch_size': 16, 'nsamples': 16, 'beam_width': 4}
    assert bounded_complexa_config(requested) == requested
    from trex import design_contracts
    monkeypatch.setattr(design_contracts, 'active_length_limits', lambda : None)

    def overrides(delta):
        return build_complexa_overrides(family='complexa_beam', candidate_id='fixture', config_delta=delta, target_id='fixture', run_name='fixture', repo=tmp_path, campaign_seed=0)
    assert not any(('batch_size=' in s for s in overrides({})))
    assert '++generation.dataloader.batch_size=16' in overrides(requested)
    assert not any(('search.max_batch_size=' in s for s in overrides(requested)))
    monkeypatch.setenv('TREX_COMPLEXA_MAX_BATCH_SIZE', '4')
    with pytest.raises(ValueError, match='no automatic clipping'):
        bounded_complexa_config(requested)
    with pytest.raises(ValueError, match='requires an explicit batch_size'):
        bounded_complexa_config({})
    assert bounded_complexa_config({'batch_size': 4}) == {'batch_size': 4}
    for invalid in (True, 0, 2.5, None):
        with pytest.raises(ValueError, match='positive integer'):
            bounded_complexa_config({'batch_size': invalid})
