"""Packaged policy/prose configuration boundaries; no provider/GPU qualification."""
from dataclasses import FrozenInstanceError
from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from trex.configuration_yaml import load_yaml
from trex.evaluation_policy import RESOURCE, StructuralBaseline, baseline
from trex.prompt_resources import text


def document():
    return load_yaml(files('trex').joinpath(RESOURCE).read_bytes())


@pytest.mark.parametrize('value', [True, -1, float('nan'), float('inf'), '90',
    {'numerator': 7, 'denominator': 0}])
def test_invalid_policy_numbers_fail_before_execution(value):
    data = document()
    data['axes']['pLDDT']['threshold'] = value
    with pytest.raises(ValueError):
        StructuralBaseline.parse(data)


def test_supported_operators_are_not_arbitrary_executable_expressions():
    data = document()
    data['axes']['binder_scRMSD']['operator'] = 'le'
    with pytest.raises(ValueError, match='comparison'):
        StructuralBaseline.parse(data)


def test_exact_rational_and_independent_immutable_parses():
    data = document()
    before = baseline()
    assert before.axes[1].threshold == 7 / 31
    data['axes']['pLDDT']['threshold'] = 91
    alternate = StructuralBaseline.parse(data)
    assert alternate.axes[0].threshold == 91
    assert baseline() is before and before.axes[0].threshold == 90
    with pytest.raises(FrozenInstanceError):
        alternate.axes[0].threshold = 92


def test_shared_yaml_loader_preserves_duplicate_rejection():
    with pytest.raises(yaml.constructor.ConstructorError, match='duplicate key'):
        load_yaml('threshold: 90\nthreshold: 91\n')


def test_shared_prose_has_one_common_composition():
    from trex.structural_campaign import role_prompt
    shared = text('evidence.labels') + text('evidence.presentation')
    assert shared.startswith('5. Labels') and '7. The presentation' in shared
    assert all(shared in role_prompt(role, 16) for role in ('planner', 'supervisor'))


def test_missing_prompt_block_cannot_silently_become_empty():
    with pytest.raises(KeyError):
        text('not_a_supported_prompt')


@pytest.mark.parametrize('value', [[], {}, None, 'unsupported'])
def test_invalid_alignment_identity_has_an_actionable_error(value):
    data = document()
    data['rmsd_definitions']['canonical_af2_binder_aligned'] = value
    with pytest.raises(ValueError, match='RMSD'):
        StructuralBaseline.parse(data)


def test_resources_are_in_the_existing_runtime_identity():
    from trex.execution.production import source_files
    from trex.prompt_resources import RESOURCE as prompt_resource
    root = Path(__file__).resolve().parents[2]
    closure = source_files(root)
    assert 'trex/' + RESOURCE in closure
    assert 'trex/' + prompt_resource in closure


@pytest.mark.parametrize('profile', ['canonical_af2_target_aligned', 'canonical_af2_binder_aligned'])
@pytest.mark.parametrize('definition', [
    'target_aligned_binder_CA_RMSD_A', 'binder_cofold_self_aligned_CA_RMSD_A'])
def test_alignment_metadata_cannot_relabel_existing_calculation(profile, definition):
    data = document()
    original = data['rmsd_definitions'][profile]
    data['rmsd_definitions'][profile] = definition
    if definition == original:
        assert dict(StructuralBaseline.parse(data).rmsd_definitions)[profile] == original
    else:
        with pytest.raises(ValueError, match='implemented evaluator'):
            StructuralBaseline.parse(data)
