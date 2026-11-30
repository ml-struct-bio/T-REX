"""Display-count authoring, validation and prepared-config forwarding."""
from pathlib import Path
import json

_COMMON_EXECUTION = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}

import pytest
import yaml

from trex import campaign_entry as ce
from trex.campaign.execution_policy import ExecutionConfig
from trex.execution.tranche_controller import _config_options
from trex.execution_example_config import execution_example_counts
from trex.tests.fixtures.campaign_definition_resolution import changed
from trex.tests.fixtures.campaign_entry_prepare_and_approve import prepared_fixture  # noqa: F401


@pytest.fixture
def definition(tmp_path):
    definition = changed(tmp_path, hours=12)
    raw = yaml.safe_load(definition.yaml_path.read_text())
    raw["execution"]["context_preset"] = "goals"
    definition.yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return ce.load_definition(definition.yaml_path)


@pytest.mark.parametrize('value', [None, {}])
def test_missing_categories_use_independent_defaults(value):
    resolved = execution_example_counts(value)
    assert resolved == {'recent': 4, 'failure': 4, 'su': 4}
    resolved['recent'] = 100
    assert execution_example_counts(value)['recent'] == 4


def test_partial_override_and_zero_are_display_choices_only():
    value = {'recent': 0, 'su': 9}
    resolved = execution_example_counts(value)
    assert resolved == {'recent': 0, 'failure': 4, 'su': 9}
    resolved['su'] = 1
    assert value == {'recent': 0, 'su': 9}
    assert execution_example_counts({'failure': 100000})['failure'] == 100000
    assert ExecutionConfig.parse({**_COMMON_EXECUTION, 'execution_example_counts': value}).environment() == ExecutionConfig.parse({**_COMMON_EXECUTION, }).environment()


@pytest.mark.parametrize('value', [[], '', 4, False, {'recent': 4, 'unknown': 0}, {1: 4}])
def test_nonmapping_and_unknown_categories_rejected(value):
    with pytest.raises(ValueError, match='execution_example_counts'):
        execution_example_counts(value)


@pytest.mark.parametrize('name', ['recent', 'failure', 'su'])
@pytest.mark.parametrize('value', [True, False, -1, 1.0, 0.5, '4', None, [], float('nan'), float('inf')])
def test_authored_and_controller_validation_use_same_numeric_contract(name, value):
    config = {'execution_example_counts': {name: value}}
    for validate in (ExecutionConfig.parse, _config_options):
        with pytest.raises(ValueError, match=f'execution_example_counts.{name}'):
            validate(config)


@pytest.mark.parametrize('value', [None, {}, {'recent': 2}, {'recent': 0, 'failure': 0, 'su': 0}])
def test_authored_roundtrip_and_controller_validation_preserve_user_choices(value):
    config = ExecutionConfig.parse({**_COMMON_EXECUTION, 'execution_example_counts': value})
    authored = json.loads(json.dumps(config.authored()))
    reread = ExecutionConfig.parse(authored)
    assert reread.execution_example_counts == value
    prepared = {'execution_example_counts': execution_example_counts(reread.execution_example_counts)}
    before = json.dumps(prepared, sort_keys=True)
    _config_options(prepared)
    assert json.dumps(prepared, sort_keys=True) == before


@pytest.mark.parametrize('value', [None, {'recent': 2, 'su': 6}, {'recent': 0, 'failure': 0, 'su': 0}])
def test_actual_prepare_forwards_display_counts_and_freezes_identity(prepared_fixture, definition, value):
    raw = yaml.safe_load(definition.yaml_path.read_text())
    raw['execution']['context_preset'] = 'goals'
    if value is not None:
        raw['execution']['execution_example_counts'] = value
    definition.yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    definition = ce.load_definition(definition.yaml_path)
    prepare, _, _ = prepared_fixture
    code, run = prepare('display-counts', extra={'campaign': definition.template['template_id']},
        **{'--config': str(definition.yaml_path),
            '--worker-gpus': None, '--max-wall-h': None, '--worker-budget-gpu-h': None, '--seed': None})
    assert code == 3  # Mock qualification does not approve a real campaign.
    manifest = json.loads((run / ce.FILES['manifest']).read_text())
    controller = json.loads((run / ce.FILES['controller_config_draft']).read_text())
    authored = yaml.safe_load((run / ce.FILES['campaign']).read_text())
    assert controller['execution_example_counts'] == execution_example_counts(value)
    assert ExecutionConfig.parse(authored['execution']).execution_example_counts == value
    assert controller['total_gpu_h'] == 48 and controller['evaluation_tranche_size'] == 1
    assert ce._manifest_files_unchanged(run, manifest) == []
