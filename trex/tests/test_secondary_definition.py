"""Goal derivation on the CD45 example: empty goals keep the SU-only scope, a goal never selects an
optimizer, and bad selections are refused before any output is written."""
import importlib.util
import json
from pathlib import Path

import pytest

from trex import campaign_entry as ce
from trex.campaign_objective import secondary_goals
from trex.tests.fixtures.cd45_example import copy_example

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('secondary_builder',ROOT/'scripts/prepare_secondary_definition.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
#: The goal of the CD45 example README.
HUMAN_AFFINITY = {'id': 'human_affinity',
                  'description': 'Improve binding affinity against the specified human target construct'}


def test_empty_goals_and_no_optimizers_preserve_su_only_scope(tmp_path):
    base = copy_example(tmp_path/'cd45', absolute=True)
    original = ce.load_definition(base)
    definition = ce.load_definition(builder.prepare(base, tmp_path/'su', optimizers=[], goals=[]))
    assert secondary_goals(json.loads(definition.context_path.read_text())) == []
    assert ce.main_scope(definition) == ce.main_scope(original)
    assert definition.template['proton'] == original.template['proton']
    assert definition.template['observations'] == original.template['observations']
    assert definition.campaign.execution.evaluation_tranche_size == 1
    assert definition.campaign.run.max_wall_hours == original.campaign.run.max_wall_hours
    assert not set(builder.OPTIMIZERS) & set(definition.methods)


def test_custom_goal_does_not_select_optimizer(tmp_path):
    goals = [dict(HUMAN_AFFINITY)]
    definition = ce.load_definition(builder.prepare(copy_example(tmp_path/'cd45', absolute=True),
        tmp_path/'ph', goals=goals, optimizers=[]))
    assert secondary_goals(json.loads(definition.context_path.read_text())) == goals
    assert not set(builder.OPTIMIZERS) & set(definition.methods)
    assert goals == [HUMAN_AFFINITY]


@pytest.mark.parametrize('kwargs', [
    {'optimizers':['invented']}, {'optimizers':['arcrefine','arcrefine']},
    {'optimizers':'arcrefine'}, {'optimizers':[{}]}, {'goals':{}},
    {'goals':[{'id':'ph'}]}, {'goals':[], 'optimizers':['proton_pottsmpnn_redesign']},
])
def test_bad_selection_rejected_before_output(tmp_path, kwargs):
    output = tmp_path/'invalid'
    with pytest.raises(ValueError):
        builder.prepare(copy_example(tmp_path/'cd45', absolute=True), output, **kwargs)
    assert not output.exists()
