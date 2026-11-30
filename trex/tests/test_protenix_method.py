"""Protenix native artifact contracts, scheduling visibility and feedback accounting."""
from trex.methods.catalog import definition_for
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from Bio.PDB import MMCIFIO
from trex.backend_extensions import BackendLaunchContext, validate_extension_records
from trex.methods import adapters
from trex_protenix.constants import PROTENIX_PROTOCOL
from trex.methods.contracts import digest, read_protein, sha256, target_identity, write_json
from trex_protenix.native import collect_outputs, prepare_input, run_protenix
from trex.methods.evidence import evaluation_feedback
from trex.output_parsers import ParserContext
from trex.schemas import TargetConstraint
from trex.tests.fixtures.evidence_methods import pdb_file, candidate, record
from trex.tests.fixtures.planner_reply import planner_reply

from trex.tests.fixtures.protenix_method import native  # noqa: F401


def test_five_samples_are_one_verified_diagnostic_evaluation(native, monkeypatch):
    (root, launch, context, folder) = native
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_protenix.adapter:create_adapter')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    collect_outputs(root, launch)
    rows = adapters.parse_output(root, context)
    assert len(rows) == 1 and rows == adapters.parse_output(root, context)
    row = rows[0]
    validate_extension_records(adapters.protenix_v2(), rows, context)
    assert 'generation_launch_id' not in row.bins
    assert row.bins['output_chain_identity'] == 'verified'
    assert not hasattr(row, "panel_ready") and (not {'pLDDT', 'iPAE', 'binder_scRMSD'} & row.metrics.keys())
    assessment = json.loads((root / 'assessment_0.json').read_text())
    assert assessment['evaluation_samples'] == 5 and assessment['unique_binders'] == 1
    assert len(json.loads((root / 'ensemble.json').read_text())) == 5
    marker = json.loads((root / 'completed_0000.json').read_text())
    assert len([name for name in marker['files'] if name.endswith('.cif')]) == 5
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    parent = replace(row, result_id='parent1', method_family='structure_refilter',
                     metrics={'pLDDT': 92.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0},
                     bins={**row.bins, "observation_profile": STRUCTURAL_BINDER_PROFILE,
                           "canonical_primary": "true", "evaluation_status": "complete",
                           "canonical_evaluation_class": "strict"})
    ev = evaluation_feedback([parent, replace(row, gpu_h=0.2)])
    group = ev['protocols'][0]
    assert group['completed_evaluations'] == group['verified_sequence_count'] == 1
    assert group['paired_evaluation_count'] == 1
    assert group['recorded_gpu_h'] == 0.2
    assert 'allocation_credit' not in ev
    assert ev['evidence_refs'] == sorted([row.result_id, 'parent1'])

@pytest.mark.parametrize('defect', ['missing_pose', 'extra_pose', 'missing_confidence', 'token_order', 'atom_order', 'plddt_units', 'pae_shape', 'iptm_nan', 'cycles', 'rank'])
def test_malformed_native_ensemble_cannot_publish(native, defect):
    (root, launch, context, folder) = native
    if defect == 'missing_pose':
        (folder / 'trex_parent_sample_4.cif').unlink()
    elif defect == 'extra_pose':
        (folder / 'extra.cif').write_bytes((folder / 'trex_parent_sample_0.cif').read_bytes())
    elif defect == 'missing_confidence':
        (folder / 'trex_parent_full_data_sample_3.json').unlink()
    else:
        confidence = defect in {'token_order', 'atom_order', 'plddt_units', 'pae_shape'}
        p = folder / ('trex_parent_full_data_sample_3.json' if confidence else 'trex_parent_summary_confidence_sample_3.json')
        data = json.loads(p.read_text())
        if defect == 'token_order':
            data['token_asym_id'] = [1, 1, 1, 0, 0]
        if defect == 'atom_order':
            data['atom_to_token_idx'] = [1, 0, 2, 3, 4]
        if defect == 'plddt_units':
            data['atom_plddt'] = [80.0] * 5
        if defect == 'pae_shape':
            data['token_pair_pae'] = [[1.0]]
        if defect == 'iptm_nan':
            data['iptm'] = float('nan')
        if defect == 'cycles':
            data['num_recycles'] = 4
        if defect == 'rank':
            data['ranking_score'] = 100.0
        p.write_text(json.dumps(data))
    with pytest.raises((ValueError, OSError)):
        collect_outputs(root, launch)
    assert not list(root.glob('completed_*.json'))

def test_protenix_worker_uses_native_settings_and_detects_changed_input(native, monkeypatch):
    (root, launch, _, _) = native
    import trex_protenix.native as protenix
    launch['runtime']['repo'] = '/pinned/protenix'
    called = []

    def run(argv, **kwargs):
        called.append(argv)
        return type('Result', (), {'returncode': 0})()
    monkeypatch.setattr(protenix.subprocess, 'run', run)
    run_protenix(root, launch)
    args = called[0]
    for (key, value) in {'--model_name': 'protenix-v2', '--model.N_cycle': '10', '--sample_diffusion.N_step': '200', '--sample_diffusion.N_sample': '5', '--seeds': '17', '--use_template': 'false'}.items():
        assert args[args.index(key) + 1] == value
    (root / 'target.a3m').write_text('>query\nAAA\n')
    with pytest.raises(ValueError, match='changed after preparation'):
        run_protenix(root, launch)
    assert len(called) == 1

def test_protenix_prepares_exact_parent_and_is_registered_for_adaptive_refilter(native, monkeypatch):
    (root, launch, _, _) = native
    for name in ('env/bin/python', 'env/bin/ninja', 'cuda/bin/nvcc', 'compiler/g++'):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\nexit 0\n')
        path.chmod(493)
    runtime = {**launch['runtime'], 'python': str(root / 'env/bin/python'), 'repo': '/repo', 'revision': 'pinned', 'data_root': '/data', 'cuda_home': str(root / 'cuda'), 'cxx': str(root / 'compiler/g++')}
    monkeypatch.setattr(adapters, 'check_runtime', lambda *a, **k: (runtime, 'assets'))
    monkeypatch.setattr(adapters, 'environment_hash', lambda runtime: 'environment')
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_protenix.adapter:create_adapter')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    from trex.capability_registry import default_registry
    cap = default_registry().get('protenix_v2')
    assert cap.role == 'refilter' and cap.requires_parent_pdb and cap.outputs_diagnostic_only
    assert cap.allowed_params == {'num_evaluations': (1, 1)}
    context = BackendLaunchContext(candidate('protenix_v2', parent_result_id='parent1'), root / 'new', TargetConstraint('toy', 'protein', chain_ids=['A']), root / 'target.pdb', '0', (60, 200), root / 'parent.pdb', 'parent1', 'A', 'B')
    command = adapters.build_launch(context, qualification_smoke=True)
    manifest = json.loads((command.output_dir / 'launch.json').read_text())
    assert manifest['protocol']['fold_settings'] == PROTENIX_PROTOCOL
    assert manifest['parent']['binder_sequence'] == 'KG'
    assert command.env['PROTENIX_ROOT_DIR'] == '/data'
    assert command.env['PATH'].split(':')[:2] == [str(root / 'env/bin'), str(root / 'cuda/bin')]
    assert command.env['CUDA_HOME'] == str(root / 'cuda')
    (root / 'reference.a3m').write_text('>query\nAAA\n')
    with pytest.raises(ValueError, match='exact full target'):
        prepare_input(root, launch)

def test_protenix_incremental_accounting_and_failure_feedback(native, monkeypatch):
    from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
    (root, launch, context, _) = native
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_protenix.adapter:create_adapter')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    collect_outputs(root, launch)
    request = WorkerOutputRequest(candidate=candidate('protenix_v2', parent_result_id='parent1'), requested_output_directory=root, target=TargetConstraint('toy', 'protein', chain_ids=['A']), tick_id='t1', target_pdb_path=str(root / 'target.pdb'), parent_pdb_path=str(root / 'parent.pdb'), parent_result_id='parent1', target_chains_csv='A', binder_chain='B', elapsed_gpu_hours=0.2)
    first = process_worker_output(request)
    assert first.parser_error is None and sum((r.gpu_h for r in first.result_records)) == 0.2
    again = process_worker_output(replace(request, previously_archived_gpu_hours=0.2, previously_archived_result_ids=frozenset((r.result_id for r in first.result_records))))
    assert not again.result_records and again.elapsed_gpu_hours_delta == 0
    failed = record(99, method_family='protenix_v2', exit_status='worker_exception', bins={'failure_category': 'cuda_oom', 'failure_excerpt': 'native CUDA allocation failed'})
    group = evaluation_feedback([failed])['protocols'][0]
    assert sum(group['failures']['by_category'].values()) == 1 and group['verified_sequence_count'] == 0
    assert group['failures']['examples'][0]['category'] == 'cuda_oom'

def test_canonical_copy_preserves_coordinates_without_copying_ancestor_graph(tmp_path, monkeypatch):
    from trex.methods import contracts
    source = pdb_file(tmp_path / 'source.pdb')
    target = target_identity(pdb_file(tmp_path / 'target.pdb', False), 'A')
    model = read_protein(source)

    class AncestorSentinel:

        def __deepcopy__(self, memo):
            raise AssertionError('Copying one residue must not traverse the parent model')
    model.xtra['sentinel'] = AncestorSentinel()
    original_read = contracts.read_protein
    monkeypatch.setattr(contracts, 'read_protein', lambda path: model if Path(path) == source else original_read(path))
    output = tmp_path / 'converted.pdb'
    contracts.canonical_pdb(source, output, target, 'KG')
    assert [a.coord.tolist() for a in read_protein(output).get_atoms()] == [a.coord.tolist() for a in model.get_atoms()]
    assert 'sentinel' in model.xtra

def test_protenix_evidence_reaches_both_roles_and_builds_a_concrete_parent_job(native, monkeypatch):
    from functools import partial
    from unittest.mock import MagicMock
    from trex import campaign_contract, planner, supervisor
    from trex.archive import Archive
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_GOAL_PROFILE
    from trex.context_profiles import SHARED_EVIDENCE
    from trex.evidence_reducer import reduce_evidence
    from trex.evaluation_policy import record_binding
    from trex.execution import campaign_runtime as runtime
    from trex.execution.tranche_controller import TrancheController
    from trex.llm.base import LLMResponse
    from trex.output_identity import annotate_output_identity, chain_sequences
    from trex.candidate_builder import build_candidates
    from trex.schemas import HypothesisCard
    (root, _, context, _) = native
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_protenix.adapter:create_adapter')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', STRUCTURAL_GOAL_PROFILE)
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', STRUCTURAL_BINDER_PROFILE)
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    target_pdb = root / 'target.pdb'
    target_context = root / 'target_context.json'
    target_context.write_text(json.dumps({'schema': 'trex.target-context',
        'target': {'sequence': 'AHH', 'sequence_sha256': hashlib.sha256(b'AHH').hexdigest(),
                   'residue_start': 1},
        'objectives': {'allocation': {'profile': 'su_per_worker_gpu_hour'}, 'secondary_goals': []},
        'diagnostics': {'enabled_groups': []}, 'sources': {}, 'claims': []}))
    monkeypatch.setenv('TREX_TARGET_CONTEXT', str(target_context))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256', sha256(target_context))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_TARGET_ID', 'toy')
    mapping = [{'pdb': ['A', number, '', aa], 'canonical': index}
               for index, (number, aa) in enumerate(((25, 'ALA'), (370, 'HIS'), (433, 'HIS')), 1)]
    config = {'schema': 'trex.tranche-controller', 'mode': 'fixed_qualification',
        'total_gpu_h': 10., 'canonical_evaluation_attempt_cap_s': 60,
        'observation_profile': STRUCTURAL_BINDER_PROFILE,
        'target_profile': {'target_id': 'toy', 'target_chains': ['A'],
            'scope': 'protenix_unit_fixture', 'structure_sha256': sha256(target_pdb),
            'sequence_sha256': digest({'A': list(chain_sequences(target_pdb)['A'])}),
            'residue_mapping': mapping, 'mapping_sha256': digest(mapping)},
        'evaluator_profile': {f'{key}_sha256': digest(key)
                              for key in ('revision', 'weights', 'settings')},
        'campaign': {'context_profile': SHARED_EVIDENCE}}
    archive = Archive(root / 'archive', target_id='toy')
    adapter = TrancheController(archive, target=TargetConstraint('toy', 'protein', chain_ids=['A']),
        target_pdb=target_pdb, config=config)
    # Explicit unit-test capability input; this is not a native qualification receipt.
    capability = {'executable': True, 'requires_parent_pdb': True, 'runtime_bucket_id': 'rb',
        'native_parameters': {'num_evaluations': {'type': 'integer', 'minimum': 1, 'maximum': 1}},
        'output_bound_semantics': {'kind': 'qualified_exact_parameter_bound',
                                   'parameter': 'num_evaluations', 'default': 1}}
    monkeypatch.setattr(runtime, 'capabilities', lambda adapter: {'protenix_v2': capability})
    collect_outputs(root, json.loads((root / 'launch.json').read_text()))
    parent = record('parent1', metrics={'pLDDT': 92.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, artifacts={'pdb_path': str(root / 'parent.pdb')})
    parent = annotate_output_identity(parent, target_pdb=target_pdb, target_chains=['A'])
    # Declare the fixture's frozen threshold policy without claiming canonical measurement.
    parent = replace(parent, bins={**parent.bins, **record_binding(adapter.evaluation_policy)})
    evaluation = replace(adapters.parse_output(root, context)[0], gpu_h=0.2)
    failure = replace(evaluation, result_id='failed_protenix', exit_status='nonzero_exit', metrics={}, gpu_h=0.1, bins={**evaluation.bins, 'failure_category': 'cuda_oom', 'failure_excerpt': 'CUDA allocation failed'})
    rows = [parent, evaluation, failure]
    for row in rows:
        archive.append(row)
    evidence = reduce_evidence(tick_id='t1', target_id='toy', target_class='protein', elapsed_wall_h=1, remaining_wall_h=4, pending_children=0, recorded_gpu_h_total=0.4, all_results=rows, window_results=rows, run_su_count=0, run_su_count_delta=0, duplicate_fraction=None, near_miss_count=0, top_bin_share=None)
    evidence = replace(evidence, parent_artifact_result_ids=['parent1'])
    evidence = runtime.project_evidence(adapter, evidence, actions=[], classified_results=[],
        spawning_actions={}, slots=1)
    from trex.methods.evidence import bind_failure_refs
    from trex.identity import RecordRef
    from trex.schemas import to_jsonable
    block = bind_failure_refs(evaluation_feedback(rows), [
        (RecordRef(adapter.origin, 'result', row.result_id, digest(to_jsonable(row))), to_jsonable(row))
        for row in rows])
    assert block['protocols'][0]['verified_sequence_count'] == 1
    assert block['protocols'][0]['recorded_gpu_h'] == pytest.approx(0.3)

    def rounded(value):
        if isinstance(value, float):
            return round(value, 6)
        if isinstance(value, dict):
            return {k: rounded(v) for (k, v) in value.items()}
        if isinstance(value, list):
            return [rounded(v) for v in value]
        return value

    lookup_context = evidence.task_context
    summary_ref = lookup_context['summary_ref']
    resolver = partial(runtime.resolve_context_refs, adapter, lookup_context)
    for role in (planner, supervisor):
        request = {'snapshot_id': lookup_context['snapshot_id'], 'needs_context_refs': [summary_ref],
                   'rationale': 'Inspect the exact independent-evaluation outcomes and measured cost.'}
        final = {'abstain': True, 'confidence': .7, 'rationale': 'No new run selected before reviewing the evaluation.'}
        if role is planner:
            final = planner_reply(**final)
        else:
            final.update(mode_mixture={'exploit': 0, 'rescue': 0, 'explore': 1},
                         candidate_decisions=[], actions=[])
        responses = [LLMResponse(text=json.dumps(obj), usage={'resolved_model_status': 'verified',
            'resolved_models': ['fixture_model'], 'input_tokens': 10, 'output_tokens': 4,
            'cost_usd': None, 'attempt_count': 1}) for obj in (request, final)]
        client = MagicMock()
        client.chat.side_effect = responses
        monkeypatch.setattr(role, 'create_client', lambda *a, _client=client, **kw: _client)
        if role is planner:
            out = planner.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolver)
        else:
            out = supervisor.call_supervisor(evidence, [], [], context_resolver=resolver)
        assert out.valid and (len(out.cards) == 1 if role is planner else out.abstain), out.fail_reason
        assert client.chat.call_count == 2
        from trex.llm.decision_sharing import expand
        wire = expand(json.loads(client.chat.call_args_list[1].args[0][0]['content']))
        expansion, = wire['context_expansions']
        assert expansion['ref'] == summary_ref
        assert rounded(expansion['row']['independent_evaluations']) == rounded(block)
    for allowed in (planner._allowed_evidence_refs(evidence, []), supervisor._allowed_evidence_refs(evidence, [], [])):
        assert {'parent1', evaluation.result_id, 'failed_protenix'} <= allowed
        assert 'fake_protenix' not in allowed
    parent_ref = next(row['ref'] for row in lookup_context['input_rows'] if row['ref']['local_id'] == 'parent1')
    h = HypothesisCard(hypothesis_id='h1', tick_created=1, evidence_refs=['parent1'], description="Independent refolding checks a concrete parent's pose", proposals=[{'method_family': 'protenix_v2', 'config_delta': {'num_evaluations': 1}, 'execution_parent_ref': parent_ref}])
    choices = [c for c in build_candidates([h], evidence) if c.method_family == 'protenix_v2']
    assert len(choices) == 1
    assert choices[0].parent_result_id == 'parent1'
    assert choices[0].config_delta == {'num_evaluations': 1}
    assert choices[0].intent_contract['execution_parent_ref'] == parent_ref
    bad = replace(h, proposals=[{**h.proposals[0], 'execution_parent_ref': {**parent_ref, 'local_id': 'nonexistent_parent'}}])
    rejected, reasons = campaign_contract.build_with_rejections([bad], evidence)
    assert not rejected
    assert any(reason.code == 'execution_parent_invalid' for reason in reasons)


@pytest.mark.parametrize('missing', ['ninja', 'nvcc', 'cxx'])
def test_protenix_rejects_incomplete_compiler_environment(tmp_path, missing):
    from trex.methods.contracts import resource_environment
    paths = {'ninja': tmp_path / 'env/bin/ninja', 'nvcc': tmp_path / 'cuda/bin/nvcc', 'cxx': tmp_path / 'g++'}
    for (name, path) in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if name != missing:
            path.write_text('#!/bin/sh\nexit 0\n')
            path.chmod(493)
    runtime = {'python': str(tmp_path / 'env/bin/python'), 'cuda_home': str(tmp_path / 'cuda'), 'cxx': str(paths['cxx'])}
    with pytest.raises(ValueError, match='requires executable'):
        resource_environment(runtime, 'protenix_v2')

def test_guideflip_capability_describes_both_validator_protocols():
    notes = adapters.guideflip().capability.notes
    assert 'native_af3_v1' in notes and 'af2_esmfold2_v1' in notes
    assert 'not an AF3-equivalent' in notes

@pytest.mark.parametrize('message,category', [('RuntimeError: Ninja is required to load C++ extensions', 'runtime_dependency'), ('fatal error: cublas_v2.h: No such file or directory', 'runtime_compilation')])
def test_native_compiler_failure_precedes_wrapper_parser_symptom(tmp_path, message, category):
    from types import SimpleNamespace
    from trex.execution.failure_evidence import classify_worker_failure
    log = tmp_path / 'worker.log'
    log.write_text(message + '\nRuntimeError: Protenix exited with status 1; inspect native worker log\n')
    slot = SimpleNamespace(out_dir=tmp_path, proc=SimpleNamespace(_trex_worker_log_path=log))
    (bins, artifacts) = classify_worker_failure(slot, return_code=1, parser_error='Wrapper reports native nonzero exit')
    assert bins['failure_category'] == category and bins['failure_phase'] == 'backend_execution'
    assert bins['failure_excerpt'] == message
    assert artifacts['worker_log'] == str(log)
