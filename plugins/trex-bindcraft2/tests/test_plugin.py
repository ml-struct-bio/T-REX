from __future__ import annotations
import csv
import io
import json
import os
import sys
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import Mock
import pytest
from Bio.PDB import MMCIFIO, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from trex.backend_extensions import BackendLaunchContext, clear_backend_adapter_cache, load_backend_adapters, validate_backend_adapter, validate_backend_command, validate_extension_records
from trex.capability_registry import default_registry, validate_config_delta
from trex.output_parsers import ParserContext, ParseError
from trex.schemas import ActionCandidate, TargetConstraint
from trex_bindcraft2 import BACKEND_REVISION, adapter
from trex_bindcraft2.parser import parse_output
from trex_bindcraft2.structures import input_identity, read_structure, chain_sequence, sha256

def pdb(chain='C', sequence=('ALA', 'GLY', 'SER'), numbers=(10, 20, 35), offset=0):
    (lines, serial) = ([], 0)
    for (i, (residue, number)) in enumerate(zip(sequence, numbers)):
        for (atom, element, dx, dy) in (('N', 'N', 0, 0), ('CA', 'C', 1.4, 0), ('C', 'C', 2.1, 1.3), ('O', 'O', 1.8, 2.5)):
            serial += 1
            lines.append(f'ATOM  {serial:5d} {atom:^4s} {residue:3s} {chain}{number:4d}    {i * 3.8 + dx:8.3f}{offset + dy:8.3f}{1.0:8.3f}  1.00 90.00          {element:>2s}\n')
    return ''.join(lines) + 'TER\nEND\n'

def candidate(delta=None):
    return ActionCandidate(candidate_id='candidate_one', hypothesis_refs=[], parent_result_id=None, method_family='bindcraft2', config_delta=delta or {})

@pytest.fixture
def case(tmp_path, monkeypatch):
    source = tmp_path / 'target.pdb'
    source.write_text(pdb())
    repo = tmp_path / 'backend'
    repo.mkdir()
    monkeypatch.setattr(adapter, 'check_runtime', lambda : (repo, Path(sys.executable), tmp_path))
    launch = BackendLaunchContext(candidate=candidate(), output_root=tmp_path / 'worker', target=TargetConstraint('test_target', 'protein', hotspots=['C20'], chain_ids=['C']), target_pdb=source, gpu_id='7', length_range=(30, 40), target_chains_csv='C', binder_chain='D')
    context = ParserContext('test_target', 'rb_bc2', 'candidate_one', ['candidate_one'], method_family='bindcraft2', tick_id='tick1', target_chains_csv='C', binder_chain='D')
    return (launch, context)

def emit(root, *, design='recipe_candidate1', recipe='recipe', sequence='L' * 30, stage='refolded', outcome='rejected', target_sequence=('ALA', 'GLY', 'SER'), metadata_binder='B', metadata_target='A', overrides=None):
    folder = root / ('2_Refolded' if stage == 'refolded' else '3_Ranked')
    structures = folder / 'Complexes' if stage == 'refolded' else folder
    structures.mkdir(parents=True, exist_ok=True)
    letters = {'L': 'LEU', 'A': 'ALA', 'S': 'SER'}
    content = pdb('A', target_sequence, tuple(range(1, len(target_sequence) + 1)))
    content = content.replace('END\n', '') + pdb('B', tuple((letters[x] for x in sequence)), tuple(range(1, len(sequence) + 1)), offset=8)
    structure = PDBParser(QUIET=True).get_structure('model', io.StringIO(content))
    writer = MMCIFIO()
    writer.set_structure(structure)
    cif = structures / f'{design}.cif'
    writer.save(str(cif))
    with cif.open('a') as handle:
        handle.write(f'_bindcraft.design {design}\n_bindcraft.binder_chains {metadata_binder}\n_bindcraft.target_chains {metadata_target}\n#\n')
    row = {'design': design, 'hash': recipe, 'Binder_Sequence': sequence, 'targets': 'target', 'outcome': outcome, 'failed_filters': 'i_pTM' if outcome == 'rejected' else '', 'pLDDT': '0.92', 'i_pTM': '0.6', 'i_pAE': '0.2', 'Binder_RMSD': '1.2'}
    row.update(overrides or {})
    table = folder / ('!_Refolded.csv' if stage == 'refolded' else '!_Ranked.csv')
    exists = table.exists()
    with table.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return (cif, table)

def test_load_and_automatic_score_conversion(monkeypatch):
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_bindcraft2.adapter:create_adapter')
    clear_backend_adapter_cache()
    try:
        assert set(load_backend_adapters(refresh=True)) == {'bindcraft2'}
        tool = load_backend_adapters()['bindcraft2']
        validate_backend_adapter(tool)
        registry = default_registry()
        assert registry.get('bindcraft2').outputs_diagnostic_only
        from trex.campaign.config import _effective_families
        (effective, _) = _effective_families(('bindcraft2',))
        assert set(effective) == {'bindcraft2', 'structure_refilter'}
        assert validate_config_delta(tool.capability, {'max_trajectories': 8, 'sequence_candidates': 16})[0] is True
    finally:
        clear_backend_adapter_cache()

@pytest.mark.parametrize('hotspots', [['C20'], []])
def test_input_translation_and_frozen_source(case, hotspots):
    (launch, _) = case
    before = sha256(launch.target_pdb)
    launch = replace(launch, target=replace(launch.target, hotspots=hotspots, forbidden_surfaces=['C35']))
    tool = adapter.create_adapter()
    validate_backend_adapter(tool)
    command = adapter.build_command(launch)
    validate_backend_command(command, launch.output_root)
    settings = json.loads((command.output_dir / 'settings.json').read_text())
    assert settings['targets'][0]['hotspots'] == ','.join(hotspots)
    assert settings['targets'][0]['coldspots'] == 'C35'
    assert settings['binder_lengths'] == [30, 40]
    assert settings.get('forced_targeting', False) is bool(hotspots)
    for key in ('core', 'resume', 'autotune', 'desperation', 'auto_multi_gpu', 'max_trajectories', 'number_of_final_designs', 'sequence_candidates'):
        assert key not in settings
    assert sha256(launch.target_pdb) == before
    assert sha256(command.output_dir / 'input_target.pdb') == before
    assert 'CUDA_VISIBLE_DEVICES' not in command.env
    assert command.argv[1] == '-I'
    assert 'JAX_PLATFORMS' in command.env

@pytest.mark.parametrize('delta', [{'max_trajectories': 0}, {'max_trajectories': True}, {'max_trajectories': 1.2}, {'max_trajectories': float('nan')}, {'max_trajectories': '1'}, {'sequence_candidates': 0}, {'number_of_final_designs': -1}, {'auto_multi_gpu': True}, {'resume': True}, {'project_folder': '/tmp/escape'}, {'target_length_min': 50, 'target_length_max': 30}])
def test_unsafe_options_rejected_before_files(case, delta):
    (launch, _) = case
    with pytest.raises(ValueError):
        adapter.build_command(replace(launch, candidate=candidate(delta)))
    assert not launch.output_root.exists()

@pytest.mark.parametrize('changes', [{'chain_ids': ['C', 'D']}, {'chain_ids': ['Z']}, {'hotspots': ['20']}, {'hotspots': ['C21']}, {'hotspots': ['A20']}, {'hotspots': ['C20', 'C20']}, {'forbidden_surfaces': ['C20']}])
def test_invalid_target_selection_fails_closed(case, changes):
    (launch, _) = case
    with pytest.raises(ValueError):
        adapter.validate_target(replace(launch, target=replace(launch.target, **changes)))

def test_resume_refuses_existing_outputs(case):
    (launch, _) = case
    adapter.build_command(launch)
    with pytest.raises(ValueError, match='Nonempty'):
        adapter.build_command(launch)

def test_parser_mapping_units_no_strict_credit_and_idempotency(case):
    (launch, context) = case
    command = adapter.build_command(launch)
    emit(command.output_dir)
    tool = adapter.create_adapter()
    records = validate_extension_records(tool, parse_output(command.output_dir, context), context)
    assert records == parse_output(command.output_dir, context)
    (record,) = records
    assert record.metrics['bindcraft2_native_pLDDT'] == 0.92
    assert record.metrics['bindcraft2_native_pLDDT_percent'] == 92
    assert record.metrics['bindcraft2_native_iPAE_angstrom'] == pytest.approx(6.2)
    assert not {'pLDDT', 'iPAE', 'binder_scRMSD'} & set(record.metrics)
    assert record.gpu_h == 0 and (not hasattr(record, "panel_ready"))
    from trex.success_criteria import is_strict_success
    assert not is_strict_success(record.metrics)
    assert record.parent_ids == context.parent_ids
    assert record.bins['native_outcome'] == 'rejected'
    identity = input_identity(Path(record.artifacts['pdb_path']), 'C')
    assert identity['sequence'] == 'AGS' and identity['residue_numbers'] == [10, 20, 35]
    model = read_structure(Path(record.artifacts['pdb_path']))
    assert chain_sequence(model['D'])[0] == 'L' * 30
    assert record.bins['binder_sequence'] == 'L' * 30
    assert 'sequence' not in record.bins

def test_kept_sequence_index_is_not_candidate_index(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out, design='recipe_candidate1', sequence='L' * 30)
    emit(out, design='recipe_candidate2', sequence='A' * 30, outcome='passed')
    emit(out, design='recipe_seq0', sequence='A' * 30, stage='ranked')
    records = parse_output(out, context)
    assert len(records) == 2
    assert len({r.result_id for r in records}) == 2
    assert all((r.bins['native_stage'] == 'refolded' for r in records))

def test_ranked_only_fallback(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out, design='recipe_seq0', stage='ranked')
    (record,) = parse_output(out, context)
    assert record.bins['native_outcome'] == 'accepted'
    assert record.bins['native_stage'] == 'ranked'

def native_ledger(out):
    return json.loads((out / 'trex_native_ledger.json').read_text())

def ineligible_finals(out):
    return [e for e in native_ledger(out)['entries'] if e['is_final'] and e['eligibility'] == 'not_eligible']

@pytest.mark.parametrize('emission,reason', [({'target_sequence': ('ALA', 'GLY')}, 'target_sequence_mismatch'), ({'target_sequence': ('ALA', 'GLY', 'ALA')}, 'target_sequence_mismatch'), ({'metadata_binder': 'A'}, 'structure_invalid'), ({'metadata_target': 'X'}, 'structure_invalid'), ({'overrides': {'Binder_Sequence': 'A' * 30}}, 'binder_sequence_mismatch'), ({'overrides': {'targets': 'human;mouse'}}, 'invalid_native_identity'), ({'overrides': {'pLDDT': '0.9;0.8'}}, 'native_metric_unit_violation')])
def test_invalid_final_is_isolated_not_eligible_with_reason(case, emission, reason):
    """One bad final never fails the launch parse; it is a typed ledger entry."""
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out, **emission)
    assert parse_output(out, context) == []
    (bad,) = ineligible_finals(out)
    assert bad['eligibility_reason'].startswith(reason)
    assert bad['native_stage'] == 'refolded' and bad['result_id'] is None

@pytest.mark.parametrize('overrides,dropped,kept', [({'pLDDT': '92'}, 'pLDDT', 'i_pAE'), ({'i_pAE': '6.2'}, 'i_pAE', 'pLDDT'), ({'i_pAE': '1.03'}, 'i_pAE', 'pLDDT')])
def test_out_of_unit_native_metric_is_dropped_and_flagged_not_the_final(case, overrides, dropped, kept):
    """An out-of-unit native diagnostic never makes a valid final not_eligible."""
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out, overrides=overrides)
    (record,) = parse_output(out, context)
    assert f'bindcraft2_native_{dropped}' not in record.metrics
    assert f'bindcraft2_native_{kept}' in record.metrics
    assert record.bins['native_unit_violation'].startswith(f'{dropped}=')
    (entry,) = [e for e in native_ledger(out)['entries'] if e['is_final']]
    assert entry['eligibility'] == 'eligible' and entry['native_unit_violation'].startswith(f'{dropped}=')

def test_normalized_ipae_upper_bound_is_af2_31_75_over_31(case):
    """PAE/31 is not a probability; values up to 31.75/31 are valid native diagnostics."""
    from trex.success_criteria import AF2_PAE_NORM_MAX
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out, overrides={'i_pAE': repr(AF2_PAE_NORM_MAX)})
    (record,) = parse_output(out, context)
    assert record.metrics['bindcraft2_native_i_pAE'] == pytest.approx(AF2_PAE_NORM_MAX)
    assert 'native_unit_violation' not in record.bins

def test_unresolved_failed_filter_names_do_not_invalidate_a_final(case, monkeypatch):
    """A margin-evaluation failure (names=None) is an unknown verdict, never a structure error."""
    from trex_bindcraft2 import parser as bc2_parser

    def broken(*args, **kwargs):
        raise AttributeError('malformed native filter rule')
    monkeypatch.setattr(bc2_parser, '_failed', broken)
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out)
    (record,) = parse_output(out, context)
    assert record.bins['native_failed_filters'] == 'unknown'
    (entry,) = [e for e in native_ledger(out)['entries'] if e['is_final']]
    assert entry['eligibility'] == 'eligible' and entry['failed_filters']['names'] is None

def test_one_bad_final_does_not_discard_others(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out, design='good_candidate1', recipe='good', sequence='L' * 30, outcome='passed')
    emit(out, design='bad_candidate1', recipe='bad', sequence='A' * 30, target_sequence=('ALA', 'GLY', 'LYS'))
    (record,) = parse_output(out, context)
    assert record.bins['bindcraft2_design'] == 'good_candidate1'
    assert record.bins['bindcraft2_wt_target_restoration'] == 'verified'
    (bad,) = ineligible_finals(out)
    assert bad['design'] == 'bad_candidate1'
    assert bad['eligibility_reason'].startswith('target_sequence_mismatch: wild-type target not restored')
    assert bad['forced_targeting'] is True
    summary = native_ledger(out)['summary']
    assert summary['finals']['by_eligibility'] == {'eligible': 1, 'not_eligible': 1}
    assert summary['diagnosis']['classification'] == 'finals_present'

def test_no_output_and_csv_without_cif_are_not_success(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    assert parse_output(out, context) == []
    (cif, _) = emit(out)
    cif.unlink()
    assert parse_output(out, context) == []

def test_symlink_artifact_escape_rejected(case, tmp_path):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (cif, _) = emit(out)
    moved = tmp_path / 'outside.cif'
    cif.rename(moved)
    cif.symlink_to(moved)
    with pytest.raises(ParseError, match='escapes'):
        parse_output(out, context)

def test_modified_settings_and_parser_context_rejected(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    with pytest.raises(ParseError, match='provenance'):
        parse_output(out, replace(context, target_id='wrong_target'))
    (out / 'settings.json').write_text('{}')
    with pytest.raises(ParseError, match='Settings changed'):
        parse_output(out, context)

def test_discovery_contract_if_host_supports_it(case):
    (launch, _) = case
    tool = adapter.create_adapter()
    if 'binding_site_capabilities' not in {f.name for f in fields(tool)}:
        assert not hasattr(tool, 'binding_site_capabilities')
        return
    from trex.backend_extensions import validate_backend_target
    for hotspots in (['C20'], []):
        validate_backend_target(tool, replace(launch, target=replace(launch.target, hotspots=hotspots)), require_discovery_support=True)

def test_real_controller_dispatch_and_result_processing(case, monkeypatch):
    (launch, context) = case
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_bindcraft2.adapter:create_adapter')
    clear_backend_adapter_cache()
    try:
        from trex import controller
        from trex.archive import Archive
        from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
        from trex.execution.score_conversion_scheduling import result_requires_score_conversion
        popen = Mock(return_value=Mock(pid=1234))
        monkeypatch.setattr(controller.subprocess, 'Popen', popen)
        archive = Archive(launch.output_root / 'archive')
        from trex.tests.fixtures.event_driven_controller import _developer_dispatch_contract
        contract = _developer_dispatch_contract(launch.candidate.method_family, launch.target.target_id)
        monkeypatch.setattr(controller, 'active_tranches', lambda _archive: contract)
        result = controller._dispatch_candidate_to_gpu(launch.candidate, gpu_id='7', archive=archive, target=launch.target, target_pdb=str(launch.target_pdb), round_id=1, archive_root=archive.root)
        assert result is not None
        (process, out, _, _, targets, binder) = result
        assert popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'] == '7'
        settings = json.loads((out / 'settings.json').read_text())
        length = settings['binder_lengths'][0]
        emit(out, sequence='L' * length)
        processed = process_worker_output(WorkerOutputRequest(candidate=launch.candidate, requested_output_directory=out, target=launch.target, tick_id='tick1', target_pdb_path=str(launch.target_pdb), target_chains_csv=targets, binder_chain=binder, elapsed_gpu_hours=0.01, runtime_bucket_id=context.runtime_bucket_id))
        assert processed.parser_error is None
        (record,) = processed.result_records
        assert record.gpu_h == pytest.approx(0.01)
        assert result_requires_score_conversion('bindcraft2', record)
        duplicate = process_worker_output(WorkerOutputRequest(candidate=launch.candidate, requested_output_directory=out, target=launch.target, tick_id='tick1', target_pdb_path=str(launch.target_pdb), target_chains_csv=targets, binder_chain=binder, elapsed_gpu_hours=0.02, runtime_bucket_id=context.runtime_bucket_id, previously_archived_gpu_hours=0.01, previously_archived_result_ids=frozenset([record.result_id])))
        assert duplicate.result_records == ()
        assert duplicate.elapsed_gpu_hours_delta == pytest.approx(0.01)
        archive.append(record)
        parent = replace(launch.candidate, method_family='structure_refilter', parent_result_id=record.result_id)
        resolved = controller._resolve_parent_artifact(archive, parent)
        assert resolved is not None
        assert Path(resolved[0]) == Path(record.artifacts['pdb_path'])
        resolved_chains = controller._resolve_pdb_chains(resolved[0], target_chain_ids=tuple(launch.target.chain_ids), target_pdb=launch.target_pdb)
        assert resolved_chains == ('C', binder)
    finally:
        clear_backend_adapter_cache()

def test_malformed_csv_uses_handled_error(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (_, table) = emit(out)
    table.write_text('design,hash\nabc,def\n')
    with pytest.raises(ParseError, match='identity columns'):
        parse_output(out, context)

def test_partial_csv_is_retried_not_success(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (_, table) = emit(out)
    original = table.read_text()
    table.write_text(original.rstrip('\n'))
    assert parse_output(out, context) == []
    table.write_text(original)
    assert len(parse_output(out, context)) == 1

def test_accepted_then_refolded_has_stable_id(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out, stage='ranked', design='recipe_seq0')
    (first,) = parse_output(out, context)
    emit(out, design='recipe_candidate3', outcome='passed')
    (later,) = parse_output(out, context)
    assert first.result_id == later.result_id
    assert first.artifacts['pdb_path'] == later.artifacts['pdb_path']

def test_insertion_code_and_missing_backbone_rejected(case):
    (launch, _) = case
    original = launch.target_pdb.read_text()
    launch.target_pdb.write_text(original.replace('C  20 ', 'C  20A'))
    with pytest.raises(ValueError, match='insertion codes'):
        adapter.validate_target(launch)
    launch.target_pdb.write_text(''.join((line for line in original.splitlines(True) if line[12:16].strip() != 'CA')))
    with pytest.raises(ValueError, match='Incomplete backbone'):
        adapter.validate_target(launch)

def test_atom_altlocs_accepted_residue_altlocs_rejected(tmp_path):
    lines = pdb().splitlines(True)
    alt = lambda line, loc, name=None: line[:16] + loc + (name or line[17:20]) + line[20:]
    atom_alt = [new for line in lines for new in ((alt(line, 'A'), alt(line, 'B'))
                if line[12:16].strip() == 'CA' and line[22:26] == '  20' else (line,))]
    (tmp_path / 'atom.pdb').write_text(''.join(atom_alt))
    assert input_identity(tmp_path / 'atom.pdb', 'C')['sequence'] == 'AGS'
    res20 = [line for line in lines if line[22:26] == '  20']  # all A atoms, then all B atoms
    first = lines.index(res20[0])
    residue_alt = (lines[:first] + [alt(line, 'A') for line in res20] + [alt(line, 'B', 'SER') for line in res20]
                   + lines[first + len(res20):])
    (tmp_path / 'residue.pdb').write_text(''.join(residue_alt))
    with pytest.raises(ValueError, match='Residue-level alternate locations'):
        input_identity(tmp_path / 'residue.pdb', 'C')

def test_timeout_salvage_can_keep_finished_candidates(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    emit(out, design='recipe_candidate1')
    (missing, _) = emit(out, design='other_candidate2', recipe='other', sequence='A' * 30)
    missing.unlink()
    records = parse_output(out, context)
    assert len(records) == 1 and records[0].bins['bindcraft2_design'] == 'recipe_candidate1'

def rewrite_cif(cif, *, remove=(), updates=None):
    data = MMCIF2Dict(str(cif))
    for key in remove:
        data.pop(key, None)
    data.update(updates or {})
    writer = MMCIFIO()
    writer.set_dict(data)
    writer.save(str(cif))

@pytest.mark.parametrize('stage', ['refolded', 'ranked'])
def test_native_cif_without_occupancy_preserves_structure(case, stage):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (cif, _) = emit(out, stage=stage)
    expected = read_structure(cif)
    rewrite_cif(cif, remove=('_atom_site.occupancy',), updates={'_bindcraft.bindcraft_revision': [BACKEND_REVISION]})
    original_hash = sha256(cif)
    (record,) = parse_output(out, context)
    actual = read_structure(Path(record.artifacts['pdb_path']))
    for (original_chain, restored_chain) in (('A', 'C'), ('B', 'D')):
        expected_atoms = list(expected[original_chain].get_atoms())
        actual_atoms = list(actual[restored_chain].get_atoms())
        assert len(expected_atoms) == len(actual_atoms)
        for (before, after) in zip(expected_atoms, actual_atoms, strict=True):
            assert before.name == after.name
            assert after.coord == pytest.approx(before.coord, abs=0.001)
            assert after.bfactor == before.bfactor
            assert after.occupancy == 1.0
    mapping = json.loads(Path(record.artifacts['chain_map_path']).read_text())
    assert mapping['normalization_assumptions'] == [{'field': '_atom_site.occupancy', 'value': 1.0, 'reason': 'omitted by pinned BC2 predicted-structure writer'}]
    assert sha256(cif) == original_hash
    assert parse_output(out, context) == [record]
    assert not hasattr(record, "panel_ready") and not hasattr(record, 'metrics_calibrated')
    assert not {'pLDDT', 'iPAE', 'binder_scRMSD'} & set(record.metrics)
    with pytest.raises(KeyError, match='occupancy'):
        input_identity(cif, 'A')

@pytest.mark.parametrize('revision', [None, 'unreviewed'])
def test_missing_occupancy_requires_native_revision(case, revision):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (cif, _) = emit(out)
    rewrite_cif(cif, remove=('_atom_site.occupancy',), updates={'_bindcraft.bindcraft_revision': [revision]} if revision else {})
    assert parse_output(out, context) == []
    (bad,) = ineligible_finals(out)
    assert 'revision' in bad['eligibility_reason']

def test_explicit_occupancy_is_not_replaced(case):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (cif, _) = emit(out)
    count = len(MMCIF2Dict(str(cif))['_atom_site.id'])
    rewrite_cif(cif, updates={'_atom_site.occupancy': ['0.5'] * count})
    (record,) = parse_output(out, context)
    model = read_structure(Path(record.artifacts['pdb_path']))
    assert all((atom.occupancy == 0.5 for atom in model.get_atoms()))
    mapping = json.loads(Path(record.artifacts['chain_map_path']).read_text())
    assert 'normalization_assumptions' not in mapping

@pytest.mark.parametrize('invalid', ['?', '.', 'invalid'])
def test_invalid_present_occupancy_is_not_defaulted(case, invalid):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (cif, _) = emit(out)
    count = len(MMCIF2Dict(str(cif))['_atom_site.id'])
    rewrite_cif(cif, updates={'_atom_site.occupancy': [invalid] * count, '_bindcraft.bindcraft_revision': [BACKEND_REVISION]})
    assert parse_output(out, context) == []
    (bad,) = ineligible_finals(out)
    assert bad['eligibility_reason'].startswith('structure_invalid')

@pytest.mark.parametrize('column,value', [('_atom_site.Cartn_x', 'invalid'), ('_atom_site.label_alt_id', 'A'), ('_atom_site.label_comp_id', 'UNK')])
def test_occupancy_fallback_keeps_other_structure_checks(case, column, value):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (cif, _) = emit(out)
    count = len(MMCIF2Dict(str(cif))['_atom_site.id'])
    rewrite_cif(cif, remove=('_atom_site.occupancy',), updates={column: [value] * count, '_bindcraft.bindcraft_revision': [BACKEND_REVISION]})
    assert parse_output(out, context) == []
    (bad,) = ineligible_finals(out)
    assert bad['eligibility_reason'].startswith('structure_invalid')

@pytest.mark.parametrize('stage', ['refolded', 'ranked'])
@pytest.mark.parametrize('omit_occupancy', [False, True])
def test_native_timing_metadata_is_not_a_multistate_score(case, stage, omit_occupancy):
    (launch, context) = case
    out = adapter.build_command(launch).output_dir
    (cif, _) = emit(out, stage=stage, overrides={'Timing': 'worker=0;start=1790726083.44;reprediction=81.58'})
    if omit_occupancy:
        rewrite_cif(cif, remove=('_atom_site.occupancy',), updates={'_bindcraft.bindcraft_revision': [BACKEND_REVISION]})
    (record,) = parse_output(out, context)
    assert 'bindcraft2_native_Timing' not in record.metrics
    assert record.gpu_h == 0.0
    assert record.metrics['bindcraft2_native_pLDDT'] == 0.92
    assert not hasattr(record, "panel_ready")
