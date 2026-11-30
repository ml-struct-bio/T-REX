"""Authored method settings reach native inputs without changing scientific credit."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest
from trex import arcrefine_adapter as arc
from trex.arcrefine_input import validate_native_parameters
from trex.observations import mouse
from trex.observations.structure import StructureMappingError, read_chains
from trex.tests.fixtures.arcrefine_adapter import context
from trex.tests.fixtures.arcrefine_input import parent  # noqa: F401
from trex.tests.fixtures.configured_mouse_input import _inputs


@pytest.mark.parametrize('params', [{}, {'num_samples': 1},
    {'num_samples': 4, 'phase_steps': [3, 4, 2], 'sampling_steps': 30,
     'recycling_steps': 2, 'carryover': False}])
def test_authored_arc_options_reach_native_config_and_keep_one_terminal(parent, tmp_path, monkeypatch, params):
    monkeypatch.setenv('TREX_ARCREFINE_PARAMETERS', json.dumps(params))
    monkeypatch.setattr(arc, 'runtime_paths', lambda: (tmp_path, Path(sys.executable)))
    monkeypatch.setattr('trex.native.gpu.physical_gpu', lambda gpu: gpu)
    ctx = context(parent, tmp_path)
    ctx.candidate.config_delta = {'max_outputs': 1, 'resource_lease': {'gpu_slots': 1}}
    command = arc.build_command(ctx)
    native = json.loads((command.output_dir / 'official_config.json').read_text())
    assert {key: native[key] for key in params} == params
    if not params:
        assert 'num_samples' not in native
    assert 'resource_lease' not in native and 'max_outputs' not in native
    assert arc.backend().estimate_budget({}) == 1
    assert 'not output sequences' in arc.backend().capability.notes


@pytest.mark.parametrize('raw', ['null', '[]', '{broken', '{"num_samples":true}',
    '{"phase_steps":[1,0,1]}', '{"custom_loss":0.5}'])
def test_invalid_authored_arc_options_fail_before_launch(raw, monkeypatch):
    monkeypatch.setenv('TREX_ARCREFINE_PARAMETERS', raw)
    with pytest.raises(ValueError):
        arc.configured_native_parameters()


def test_arc_native_options_do_not_add_pilot_upper_bounds():
    values = {'num_samples': 17, 'sampling_steps': 1001, 'phase_steps': [500, 500, 100]}
    assert validate_native_parameters(values) == values


def test_optional_ortholog_fit_bound_is_diagnostic_and_species_endpoint_are_authored(tmp_path):
    hp, mp, design, pairs = _inputs(tmp_path)
    lines = mp.read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith('ATOM') and line[12:16].strip() == 'CA')
    line = lines[index]
    lines[index] = line[:30] + f'{float(line[30:38]) + 30.:8.3f}' + line[38:]
    mp.write_text('\n'.join(lines) + '\n')
    config = {'pdb': str(mp), 'correspondence': str(pairs), 'scope': 'configured_ortholog',
              'chain_map': {'A': 'X'}, 'endpoint_pH': 6.8,
              'species': 'rat', 'reference_species': 'human'}
    binding = mouse.configured_target(human_pdb=hp, target_chains=['A'], config=config)
    result = mouse.prepare_configured_pose(design_pdb=design,
        design_chain_map={'target_chains': ['T'], 'binder_chain': 'B'},
        binding=binding, out_pdb=tmp_path / 'unrestricted.pdb')
    assert result['rmsd_A'] > 2 and result['declared_max_rmsd_A'] is None
    assert result['endpoint_pH'] == 6.8 and result['target_binding']['target_profile']['species'] == 'rat'
    before, after = read_chains(design), read_chains(tmp_path / 'unrestricted.pdb')
    assert np.array_equal([r.ca for r in before['B']], [r.ca for r in after[result['binder_chain']]])
    strict = mouse.configured_target(human_pdb=hp, target_chains=['A'],
                                    config={**config, 'max_superposition_rmsd_A': 2.})
    with pytest.raises(StructureMappingError, match='exceeds declared bound'):
        mouse.prepare_configured_pose(design_pdb=design,
            design_chain_map={'target_chains': ['T'], 'binder_chain': 'B'},
            binding=strict, out_pdb=tmp_path / 'restricted.pdb')


@pytest.mark.parametrize('value', [True, -1, float('inf'), float('nan')])
def test_ortholog_optional_bound_still_validates_explicit_input(tmp_path, value):
    hp, mp, _, pairs = _inputs(tmp_path)
    with pytest.raises(StructureMappingError, match='max_superposition'):
        mouse.configured_target(human_pdb=hp, target_chains=['A'], config={
            'pdb': str(mp), 'correspondence': str(pairs), 'scope': 'configured_ortholog',
            'chain_map': {'A': 'X'}, 'endpoint_pH': 7.1, 'max_superposition_rmsd_A': value})
