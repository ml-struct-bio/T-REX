"""User-authored biological requirements reach frozen tools and both decision roles."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from trex import campaign_entry as ce
from trex.campaign.target_assets import parse_ph
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


def _goal(tools=()):
    return {'id': 'operator_endpoint',
            'description': 'Compare binding on the declared constructs and conditions',
            'tools': list(tools),
            'criteria': {'max_KD_nM': 20, 'min_off_on_KD_ratio': 10}}


def _configured(path, *, ph=None, design=None, tools=()):
    raw = yaml.safe_load(path.read_text())
    raw['variant'] = {'selected': 'target_goals', 'target_goals': {'secondary_goals': [_goal(tools)]}}
    if ph is not None:
        raw['target']['ph'] = ph
    if design is not None:
        raw['execution']['proton_design'] = design
    template = json.loads((ROOT / 'config/campaigns/structural.template.json').read_text())
    template_path = path.parent / 'tools.json'
    template_path.write_text(json.dumps(template))
    raw['execution']['tranche_config_path'] = str(template_path)
    path.write_text(yaml.safe_dump(raw))
    return ce.load_definition(path)


def _freeze(definition, tmp_path):
    from trex.campaign.definition_resolution import launch_values
    from trex.tests.fixtures.campaign_definition_resolution import args
    run = tmp_path / 'run'
    run.mkdir()
    (run / ce.FILES['target_constraint']).write_text(definition.constraint_path.read_text())
    launch = ce.parse_launch(**launch_values(definition, args())[0])
    frozen = ce.write_run_campaign(definition, run, source_root=ROOT, launch=launch,
        families=list(definition.methods) + ['structure_refilter'], claude_binary='/opt/claude')
    raw = yaml.safe_load(frozen.read_text())
    context_path = Path(raw['memory']['target_context_path'])
    return raw, context_path, json.loads(context_path.read_text())


@pytest.mark.parametrize('ph', [{}, {'on_pH': 6.0}, {'on_pH': 6.0, 'off_pH': 6.0},
    {'on_pH': True, 'off_pH': 7.4}, {'on_pH': float('nan'), 'off_pH': 7.4},
    {'on_pH': 6.0, 'off_pH': 15.0}, {'on_pH': '6.0', 'off_pH': 7.4}])
def test_invalid_endpoint_values_fail_before_preparation(ph):
    with pytest.raises(ValueError, match='target.ph'):
        parse_ph(ph)


def test_inline_criteria_and_endpoints_reach_both_final_roles(target_campaign, campaign, monkeypatch, tmp_path):
    from dataclasses import replace
    from trex import campaign_contract, planner, supervisor
    from trex.execution import campaign_runtime as runtime
    from trex.llm.context_packing import pack_request
    from trex.schemas import ResultRecord
    adapter, evidence = campaign
    definition = _configured(target_campaign(adapter.target.target_id), ph={'on_pH': 6.2, 'off_pH': 7.1}, tools=())
    _, context_path, context = _freeze(definition, tmp_path)
    monkeypatch.setenv('TREX_TARGET_CONTEXT', str(context_path))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256', hashlib.sha256(context_path.read_bytes()).hexdigest())
    snapshot = runtime.project(adapter, evidence,
        classified_results=list(adapter.archive.iter_records(ResultRecord)), spawning_actions={})
    evidence = replace(evidence, task_context=snapshot)
    for role, body in (('planner', planner.build_user_prompt(evidence, [], [])),
                       ('supervisor', supervisor.build_user_prompt(evidence, [], []))):
        request = pack_request(json.loads(body), campaign_contract.system_prompt(role))
        goal = json.loads(request['validation_payload'])['task_context']['goal']
        assert goal['secondary_goals'] == [_goal()]
        assert goal['assay_conditions'] == context['objectives']['assay_conditions']
        assert goal['experimental_endpoints'] == 'unmeasured'
    assert definition.template['proton'] == {}


def test_optional_species_inputs_and_absent_numeric_fit_gate_are_frozen(target_campaign, tmp_path):
    path = target_campaign()
    raw = yaml.safe_load(path.read_text())
    mouse = path.parent / 'ortholog.pdb'
    mouse.write_text((path.parent / 'target.pdb').read_text().replace(' A ', ' X '))
    pairs = path.parent / 'pairs.json'
    pairs.write_text(json.dumps([[f'A{i}', f'X{i}'] for i in range(1, 9)]))
    raw['target']['mouse'] = {'pdb': mouse.name, 'correspondence': pairs.name,
        'chain_map': {'A': 'X'}, 'scope': 'operator_construct', 'endpoint_pH': 7.1,
        'species': 'rat', 'reference_species': 'human'}
    path.write_text(yaml.safe_dump(raw))
    definition = _configured(path, tools=('mouse_af2_refold',))
    binding = definition.template['target']['mouse']
    assert binding['max_superposition_rmsd_A'] is None
    assert binding['target_profile']['species'] == 'rat'
    frozen, _, context = _freeze(definition, tmp_path)
    assert frozen['target']['mouse']['species'] == 'rat'
    assert context['objectives']['assay_conditions']['cross_species'] == {
        'reference_species': 'human', 'species': 'rat', 'endpoint_pH': 7.1, 'measurement_status': 'unmeasured'}


def test_native_arcrefine_settings_are_authored_then_exported(target_campaign):
    from trex.campaign.config import parse_campaign
    path = target_campaign()
    assert json.loads(parse_campaign(path).execution.environment()['TREX_ARCREFINE_PARAMETERS']) == {}
    raw = yaml.safe_load(path.read_text())
    raw['execution']['arcrefine'] = {'native_parameters': {'num_samples': 1, 'sampling_steps': 400}}
    path.write_text(yaml.safe_dump(raw))
    assert json.loads(parse_campaign(path).execution.environment()['TREX_ARCREFINE_PARAMETERS']) == {
        'num_samples': 1, 'sampling_steps': 400}
    raw['execution']['arcrefine']['native_parameters']['num_samples'] = 0
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match='positive integer'):
        parse_campaign(path)
