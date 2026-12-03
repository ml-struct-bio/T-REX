"""CPU contracts only. These fixtures do not establish model/GPU qualification."""
from trex.methods.catalog import definition_for
from trex.schemas import ActionCandidate
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from trex.backend_extensions import BackendLaunchContext, validate_backend_adapter, validate_extension_records
from trex.campaign.execution_policy import ExecutionConfig
from trex.diagnostic_progress import progress_summary
from trex.execution.score_conversion_scheduling import result_requires_score_conversion
from trex.methods import adapters
from trex.methods.assessment import assess
from trex_esmfold2.constants import FOLD_PROTOCOL, HERO_CRITICS, SCALING_CRITICS
from trex.methods.contracts import complex_identity, digest, sha256, target_identity, translate_hotspots, validate_critics, write_json
from trex.methods.geometry import pae_metrics, pose_agreement
from trex.methods.scheduling import required_esm_candidates
from trex.methods.worker import guideflip_settings, publish
from trex.output_parsers import ParserContext
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint
from trex.tests.fixtures.planner_reply import planner_reply


from trex.tests.fixtures.evidence_methods import (  # noqa: F401
    pdb_file,
    record,
    candidate,
    completed,
    assert_current_feedback_lookup,
)


def progress(records, recent):
    return progress_summary(records, recent, {'ipTM': (None, 0.7, 'increase', 0.1), 'min_ipae': (None, 0.1, 'decrease', 0.1)}, lambda row, axis: row.metrics.get(axis))

def improved_records():
    return [replace(record(i), metrics={'ipTM': 0.2 if i < 3 else 0.8}) for i in range(6)]

def test_progress_requires_disjoint_launches_and_never_credits_absolute_quality():
    assert progress([record(0, metrics={'ipTM': 0.99})], {'0'})['credit'] == 0
    rows = improved_records()
    assert progress(rows, {'3', '4', '5'})['credit'] == 0.5
    same_launch = [replace(r, bins={**r.bins, 'generation_launch_id': 'one'}) for r in rows]
    assert progress(same_launch, {'3', '4', '5'})['credit'] == 0

def test_progress_deduplicates_sequences_and_separates_protocols():
    rows = improved_records()
    dup = [replace(r, artifacts=rows[0].artifacts) for r in rows]
    assert progress(dup, {'3', '4', '5'})['credit'] == 0
    changed = [replace(r, bins={**r.bins, 'scoring_protocol_sha256': 'new'}) if i >= 3 else r for (i, r) in enumerate(rows)]
    assert progress(changed, {'3', '4', '5'})['credit'] == 0
    assert len(progress(changed, {'3', '4', '5'})['strata']) == 2

def test_regression_and_unverified_identity_block_progress():
    rows = [replace(r, metrics={**r.metrics, 'min_ipae': 0.1 if i < 3 else 0.6}) for (i, r) in enumerate(improved_records())]
    assert progress(rows, {'3', '4', '5'})['credit'] == 0
    rows = [replace(r, bins={**r.bins, 'output_chain_identity': 'unresolved'}) for r in rows]
    assert progress(rows, {'3', '4', '5'})['excluded_unverified_records'] == 6

def test_execution_policy_optin_preserves_defaults():
    prepared = {'tranche_config_path': 'fixture-prepared.json'}
    assert ExecutionConfig.parse(prepared).diagnostic_credit == 'legacy'
    assert not ExecutionConfig.parse(prepared).require_esmfold2
    with pytest.raises(ValueError):
        ExecutionConfig.parse({**prepared, 'diagnostic_credit': 'many_metrics'})
    with pytest.raises(ValueError):
        ExecutionConfig.parse({**prepared, 'require_esmfold2': 'yes'})

@pytest.mark.parametrize('family', ('esmfold2_full','esmfold2_fast','esmfold2_design','guideflip','protenix_v2'))
def test_registration_has_no_gpu_import_or_su_credit(family):
    adapter = adapters.create_adapter(family)
    validate_backend_adapter(adapter)
    assert adapter.capability.outputs_diagnostic_only
    assert adapter.incremental_parse_interval_seconds == 60
    if family in {'esmfold2_full', 'esmfold2_fast', 'protenix_v2'}:  # the refilter families
        assert adapter.capability.requires_parent_pdb

@pytest.mark.parametrize('family', ['esmfold2_full', 'esmfold2_fast'])
def test_advisory_evaluator_cannot_recurse(family):
    adapter = adapters.create_adapter(family)
    registry = SimpleNamespace(get=lambda _: adapter.capability)
    row = record(1, method_family=family, artifacts={'pdb_path': '/tmp/pose.pdb'})
    assert not result_requires_score_conversion(family, row, capability_registry=registry)

def test_hotspots_are_author_number_mapped_not_offset(tmp_path):
    target = target_identity(pdb_file(tmp_path / 'target.pdb', False), 'A')
    assert translate_hotspots(['A370', 'A433'], target) == ['H2', 'H3']
    for bad in (['B370'], ['A371'], ['H370'], ['A370', 'A370']):
        with pytest.raises(ValueError):
            translate_hotspots(bad, target)

def test_target_copy_and_sequence_mismatch_are_rejected(tmp_path):
    pdb = pdb_file(tmp_path / 'complex.pdb')
    assert complex_identity(pdb, 'AHH')['binder_sequence'] == 'KG'
    with pytest.raises(ValueError):
        complex_identity(pdb, 'AHH', 'KK')
    pdb.write_text(pdb.read_text().replace('LYS B', 'ALA B').replace('GLY B', 'HIS B'))
    with pytest.raises(ValueError):
        complex_identity(pdb, 'AHH', 'KG')

def test_pose_and_contact_pae_have_explicit_different_denominators(tmp_path):
    parent = pdb_file(tmp_path / 'parent.pdb')
    same = pdb_file(tmp_path / 'same.pdb')
    changed = pdb_file(tmp_path / 'changed.pdb', shifted=2)
    assert pose_agreement(same, parent, 'AHH', 'KG')['binder_pose_ca_rmsd_angstrom'] < 1e-06
    assert pose_agreement(changed, parent, 'AHH', 'KG')['binder_pose_ca_rmsd_angstrom'] == pytest.approx(2)
    pae = np.full((5, 5), 20.0)
    pae[:3, 3] = 2
    pae[3, :3] = 2
    metrics = pae_metrics(pae, parent, 'AHH', 'KG')
    assert metrics['contact_pae_mean_angstrom_8A'] == 2
    assert metrics['interchain_pae_mean_angstrom'] == 11
    with pytest.raises(ValueError):
        pae_metrics(pae[:4, :4], parent, 'AHH', 'KG')

def critics():
    return [{'batch_idx': 0, 'critic_name': name, 'designed_sequence': 'AHH|KG', 'is_scaling_critic': name in SCALING_CRITICS, 'complex': None if name in SCALING_CRITICS else object()} for name in HERO_CRITICS + SCALING_CRITICS]

def test_full_critic_coverage_never_downgrades():
    rows = critics()
    validate_critics(rows, ['AHH|KG'])
    for wrong in (rows[:4], rows[:-1] + [rows[0]], rows + [rows[0]]):
        with pytest.raises(ValueError):
            validate_critics(wrong, ['AHH|KG'])
    rows[0]['designed_sequence'] = 'AHH|KK'
    with pytest.raises(ValueError):
        validate_critics(rows, ['AHH|KG'])

@pytest.mark.parametrize('supplied, expected', [
    ('omitted', None), (None, None), ('', None), ('dispatch17', 'dispatch17'), (' dispatch17 ', ' dispatch17 '),
])
def test_shared_parser_tick_normalization_survives_native_parse_and_archive(completed, supplied, expected):
    from trex.archive import Archive
    root, _, context = completed
    if supplied != 'omitted':
        context = replace(context, tick_id=supplied)
    assert context.tick_id == expected
    control, = adapters.parse_output(root, replace(context, tick_id='dispatch17'))
    parsed, = adapters.parse_output(root, context)
    assert parsed == replace(control, tick_id=expected)
    archive = Archive(root / 'archive')
    archive.append(parsed)
    original = (archive.root / 'result_records.jsonl').read_bytes()
    reopened, = Archive(archive.root).iter_records(ResultRecord)
    assert reopened == parsed and reopened.tick_id == expected
    assert json.loads(original)['tick_id'] == expected
    assert (archive.root / 'result_records.jsonl').read_bytes() == original

def test_completed_parser_identity_native_namespace_and_idempotence(completed):
    (root, launch, context) = completed
    first = adapters.parse_output(root, context)
    assert first == adapters.parse_output(root, context)
    assert len(first) == 1 and first[0].gpu_h == 0
    assert not hasattr(first[0], "panel_ready")
    assert not {'pLDDT', 'iPAE', 'binder_scRMSD'} & first[0].metrics.keys()
    assert first[0].bins['output_chain_identity'] == 'verified'
    assert first[0].bins['binder_sequence'] == 'KG'
    assert not {'sequence', 'seq', 'binder_sequence'} & first[0].artifacts.keys()
    validate_extension_records(adapters.esmfold2_full(), first, context)

def test_changed_completed_artifact_is_rejected(completed):
    (root, _, context) = completed
    (root / 'complex_0.pdb').write_text('changed')
    with pytest.raises(ValueError, match='Changed completed artifact'):
        adapters.parse_output(root, context)

def test_missing_or_fast_evaluation_does_not_rank(completed):
    (root, launch, context) = completed
    native = record(10, artifacts={'pdb_path': str(root / 'parent.pdb')})
    report = assess([native], target_sequence='AHH', required_protocol=launch['protocol_sha256'])
    assert report['candidates'][0]['rank'] is None
    evaluated = adapters.parse_output(root, context)
    report = assess([native, *evaluated], target_sequence='AHH', required_protocol=launch['protocol_sha256'])
    assert report['candidates'][0]['rank'] == 1
    assert report['candidates'][0]['esmfold2_n'] == 1
    wrong_protocol = assess(evaluated, target_sequence='AHH', required_protocol='different')
    assert wrong_protocol['candidates'][0]['rank'] is None

def test_assessment_marker_is_required(completed):
    (root, launch, context) = completed
    evaluated = adapters.parse_output(root, context)
    (root / 'completed_0000.json').unlink()
    report = assess(evaluated, target_sequence='AHH', required_protocol=launch['protocol_sha256'])
    assert not report['candidates']
    assert 'completion marker' in report['warnings'][0]['reason']

def test_failure_reason_is_visible_to_host_parser(tmp_path):
    target = pdb_file(tmp_path / 'target.pdb', False)
    write_json(tmp_path / 'launch.json', {'family': 'esmfold2_design', 'candidate_id': 'candidate1', 'target_id': 'toy', 'target': {'file': target.name, 'sha256': sha256(target)}})
    write_json(tmp_path / 'failure.json', {'stage': 'esmfold2_design', 'exception': 'OutOfMemoryError', 'message': 'scaling critic failed'})
    context = ParserContext('toy', 'rb', 'candidate1', ['candidate1'], 'esmfold2_design')
    with pytest.raises(ValueError, match='OutOfMemoryError: scaling critic failed'):
        adapters.parse_output(tmp_path, context)

def test_required_queue_deduplicates_and_never_uses_advisory_result(monkeypatch):
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_esmfold2.adapter:full')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    row = record(0, metrics={'pLDDT': 92, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, artifacts={'pdb_path': '/tmp/valid.pdb'})
    planned = required_esm_candidates([row], candidate())
    assert len(planned) == 1
    assert not required_esm_candidates([row], candidate(), planned)
    advisory = replace(row, method_family='esmfold2_full')
    assert not required_esm_candidates([advisory], candidate())

def test_guideflip_keeps_structured_target_and_native_loss_defaults(tmp_path):
    launch = {'runtime': {'af3': {'python': '/env/python', 'script': '/af3/run.py', 'model_dir': '/models'}}, 'target': {'file': 'target.pdb', 'chain': 'A'}, 'hotspots_author': ['A370', 'A433'], 'length_range': [60, 120], 'count': 1}
    settings = guideflip_settings(tmp_path, launch)
    assert settings['rm_target'] is False and settings['config'] == {}
    assert settings['hotspot'] == 'A370,A433'
    assert all((v['enabled'] for v in settings['filters'].values()))

def test_prepare_is_explicit_and_qualification_missing_fails_preflight(monkeypatch, tmp_path):
    monkeypatch.delenv('TREX_METHODS_RUNTIME', raising=False)
    (ok, reason) = adapters.preflight('esmfold2_design')
    assert not ok and 'TREX_METHODS_RUNTIME' in reason
    runtime = {'python': '/env/python', 'repo': '/upstream/esm', 'revision': 'pinned', 'hf_hub_cache': '/cache', 'ccd_path': '/cache/ccd.pkl'}
    monkeypatch.setattr(adapters, 'check_runtime', lambda *a, **k: (runtime, 'assets'))
    monkeypatch.setattr(adapters, 'environment_hash', lambda runtime: 'test_environment')
    target = pdb_file(tmp_path / 'target.pdb', False)
    parent = pdb_file(tmp_path / 'parent.pdb')
    context = BackendLaunchContext(candidate(), tmp_path / 'output', TargetConstraint('toy', 'protein', chain_ids=['A'], hotspots=['A370', 'A433']), target, '0', (60, 120), parent, 'parent1', 'A', 'B')
    command = adapters.build_launch(context, qualification_smoke=True)
    assert command.argv[1:3] == ('-m', 'trex.methods.worker')
    launch = json.loads((command.output_dir / 'launch.json').read_text())
    assert launch['hotspots_sequence'] == ['H2', 'H3']
    assert launch['protocol']['fold_settings'] == FOLD_PROTOCOL
    assert launch['parent']['binder_sequence'] == 'KG'
    with pytest.raises(ValueError, match='fresh output'):
        adapters.build_launch(context, qualification_smoke=True)

def test_incremental_extension_output_charges_worker_time_once(completed, monkeypatch):
    from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
    (root, _, _) = completed
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_esmfold2.adapter:full')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    request = WorkerOutputRequest(candidate=candidate(parent_result_id='parent1'), requested_output_directory=root, target=TargetConstraint('toy', 'protein', chain_ids=['A']), tick_id='t1', target_pdb_path=str(root / 'target.pdb'), parent_pdb_path=str(root / 'parent.pdb'), parent_result_id='parent1', target_chains_csv='A', binder_chain='B', elapsed_gpu_hours=1.25)
    first = process_worker_output(request)
    assert first.parser_error is None
    assert sum((r.gpu_h for r in first.result_records)) == 1.25
    ids = frozenset((r.result_id for r in first.result_records))
    second = process_worker_output(replace(request, elapsed_gpu_hours=1.5, previously_archived_gpu_hours=1.25, previously_archived_result_ids=ids))
    assert second.result_records == ()
    assert second.elapsed_gpu_hours_delta == 0.25
    assert second.duplicate_record_count == 1

def test_bounded_feedback_changes_next_probe_without_minting_su(monkeypatch):
    from trex.evidence_reducer import _route_diagnostic_improvement
    from trex.schemas import RouteValueSummary
    from trex.tests.fixtures.rescue_chain_and_walltime import _evidence
    monkeypatch.setenv('TREX_DIAGNOSTIC_CREDIT', 'bounded_progress_v1')
    rows = [replace(r, metrics={'complexa_native_ipTM': 0.1 if i < 3 else 0.95}) for (i, r) in enumerate(improved_records())]
    (score, axes, n) = _route_diagnostic_improvement(rows, {'3', '4', '5'})
    assert score == 0.5 and n == 3
    route = RouteValueSummary(strategy_key='route::complexa_mcts:complexa_mcts_default:diag', scope='route', family='complexa_mcts', root_family='complexa_mcts', action_family='complexa_mcts', scoring_family='structure_refilter', operator_id='complexa_mcts_default', config_signature='diag', route_role='generator_with_af2_score_conversion', config_delta={'weights_iptm': 0.2}, route_gpu_h=4.0, attempts=6, completions=6, strict_count=0, new_su=0, record_recent_new_su=0, near_miss_count=0, near_miss_recent=0, status='defer', marginal_status='observed', pending_score_conversion_count=0, diagnostic_improvement_score=score, diagnostic_improvement_axes=axes, diagnostic_improvement_n=n, evidence_refs=[r.result_id for r in rows])
    evidence = replace(_evidence(), route_values=[route])
    assert route.new_su == 0 and evidence.run_su_count == 0

def test_bad_schema_is_a_parse_failure_not_controller_exception(completed, monkeypatch):
    from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
    (root, _, _) = completed
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_esmfold2.adapter:full')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    write_json(root / 'completed_0000.json', {'status': 'completed', 'launch_sha256': sha256(root / 'launch.json')})
    request = WorkerOutputRequest(candidate=candidate(), requested_output_directory=root, target=TargetConstraint('toy', 'protein', chain_ids=['A']), tick_id='t', parent_result_id='parent1', elapsed_gpu_hours=0.2)
    parsed = process_worker_output(request)
    assert parsed.result_records == ()
    assert 'Malformed method output' in parsed.parser_error
    assert parsed.elapsed_gpu_hours_delta == 0.2


def test_refilter_fast_cannot_satisfy_full_requirement(completed):
    (root, launch, context) = completed
    fast_definition = definition_for('esmfold2_fast')
    fast = {**launch, 'family': 'esmfold2_fast', 'method_provider': fast_definition.provider, 'method_definition': fast_definition.spec}
    fast['protocol'] = {**launch['protocol'], 'family': 'esmfold2_fast'}
    fast['protocol_sha256'] = digest(fast['protocol'])
    write_json(root / 'launch.json', fast)
    publish(root, fast, 0, 'KG', root / 'parent.pdb', {'iptm': 0.99, 'binder_pose_ca_rmsd_angstrom': 0.01}, {}, [])
    rows = adapters.parse_output(root, replace(context, method_family='esmfold2_fast'))
    result = assess(rows, target_sequence='AHH', required_protocol=fast['protocol_sha256'])
    assert result['candidates'][0]['rank'] is None

def test_fractional_and_boolean_native_work_counts_are_rejected(monkeypatch, tmp_path):
    runtime = {'python': '/env/python', 'repo': '/repo', 'revision': 'sha', 'hf_hub_cache': '/cache', 'ccd_path': '/cache/ccd.pkl'}
    monkeypatch.setattr(adapters, 'check_runtime', lambda *a, **k: (runtime, 'assets'))
    monkeypatch.setattr(adapters, 'environment_hash', lambda runtime: 'test_environment')
    target = pdb_file(tmp_path / 'target.pdb', False)
    for count in (True, 1.5):
        ctx = BackendLaunchContext(candidate('esmfold2_design', config_delta={'num_designs': count}), tmp_path / 'output', TargetConstraint('toy', 'protein', chain_ids=['A']), target, '0', (60, 120))
        with pytest.raises(ValueError, match='integer'):
            adapters.build_launch(ctx, qualification_smoke=True)

@pytest.mark.parametrize('complete', [True, False])
def test_synthetic_design_worker_publishes_only_complete_native_ensemble(tmp_path, complete):
    from Bio.PDB import MMCIFIO
    from trex.methods.contracts import read_protein
    from trex.methods.worker import run_design
    parent = pdb_file(tmp_path / 'pose.pdb')
    cif = tmp_path / 'mock_model.cif'
    writer = MMCIFIO()
    writer.set_structure(read_protein(parent))
    writer.save(str(cif))
    target = pdb_file(tmp_path / 'target.pdb', False)
    repo = tmp_path / 'upstream'
    tutorial = repo / 'cookbook/tutorials/binder_design.py'
    tutorial.parent.mkdir(parents=True)
    code = "from trex_esmfold2.constants import HERO_CRITICS, SCALING_CRITICS, INVERSION_MODELS\nMUTABLE_TOKEN = '#'\nSTEPS = 150\nclass Complex:\n    def to_mmcif_string(self): return " + repr(cif.read_text()) + "\nclass NativeTensor:\n    def detach(self): return self\n    def cpu(self): return self\n    def numpy(self): raise TypeError('Got unsupported ScalarType BFloat16')\n    def tolist(self): return [0.5, 1.0]\nclass ESMFold2Design:\n    inversion_model_names = INVERSION_MODELS\n    hero_critic_hf_paths = HERO_CRITICS\n    def load(self, use_scaling_critics):\n        assert use_scaling_critics is True\n        self.scaling_critic_hf_paths = SCALING_CRITICS\n    def design(self, **kwargs):\n        assert kwargs['target_sequence'] == 'AHH'\n        assert kwargs['binder_sequence'] == '##'\n        assert kwargs['target_hotspot_ids'] == ['H2', 'H3']\n        names = HERO_CRITICS + (SCALING_CRITICS if " + repr(complete) + " else ())\n        rows = [dict(batch_idx=0, critic_name=n, designed_sequence='AHH|KG',\n                     is_scaling_critic=n in SCALING_CRITICS,\n                     is_antibody=False, cdr_distogram_iptm_proxy=float('nan'),\n                     complex=None if n in SCALING_CRITICS else Complex(),\n                     iptm=None if n in SCALING_CRITICS else .8, final_loss=.1) for n in names]\n        return ['AHH|KG'], {0: {'loss': .1, 'bf16_values': NativeTensor()}}, rows\n"
    tutorial.write_text(code)
    protocol = {'family': 'esmfold2_design'}
    launch = {'family': 'esmfold2_design', 'candidate_id': 'candidate1', 'target_id': 'toy', 'runtime': {'repo': str(repo)}, 'count': 1, 'length_range': [2, 2], 'target': {**target_identity(target, 'A'), 'file': target.name}, 'parent': None, 'seed': 1, 'protocol': protocol, 'protocol_sha256': digest(protocol), 'hotspots_sequence': ['H2', 'H3']}
    definition = definition_for(launch['family'])
    launch.update(method_provider=definition.provider, method_definition=definition.spec)
    write_json(tmp_path / 'launch.json', launch)
    if not complete:
        with pytest.raises(ValueError, match='Incomplete/duplicate'):
            run_design(tmp_path, launch)
        assert not list(tmp_path.glob('completed_*.json'))
    else:
        run_design(tmp_path, launch)
        context = ParserContext('toy', 'rb', 'candidate1', ['candidate1'], 'esmfold2_design')
        rows = adapters.parse_output(tmp_path, context)
        assert len(rows) == 1
        assert rows[0].metrics['esmfold2_design_completed_critics'] == 19
        saved_critics = json.loads((tmp_path / 'critics_0.json').read_text())
        assert len(saved_critics) == 19
        assert all((r['cdr_distogram_iptm_proxy'] is None for r in saved_critics))
        assert all((r['metric_status']['cdr_distogram_iptm_proxy']['reason'] == 'non_antibody_binder' for r in saved_critics))
        assert len(list(tmp_path.glob('0_ESMFold*.cif'))) == 4
        saved_trajectory = json.loads((tmp_path / 'trajectory_0.json').read_text())
        assert saved_trajectory['0']['bf16_values'] == [0.5, 1.0]

def test_pae_chain_order_is_verified_even_when_matrix_size_matches():
    from trex.methods.geometry import verify_token_order
    value = SimpleNamespace(sequence=['ALA', 'HIS', 'HIS', 'LYS', 'GLY'], chain_id=[0, 0, 0, 1, 1], metadata=SimpleNamespace(chain_lookup={0: 'A', 1: 'B'}))
    verify_token_order(value, 'AHH', 'KG')
    value.chain_id = [1, 1, 1, 0, 0]
    with pytest.raises(ValueError, match='token/chain order'):
        verify_token_order(value, 'AHH', 'KG')

@pytest.mark.usefixtures('structural_campaign_profile')
def test_independent_measurements_reach_both_models_with_valid_references(completed, monkeypatch):
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
    from trex.evaluation_policy import record_binding, resolve
    from trex.methods.evidence import evaluation_feedback
    from trex.output_identity import annotate_output_identity
    from trex.evidence_reducer import reduce_evidence
    from trex import planner, supervisor
    (root, _, context) = completed
    parent = record('parent1', method_family='structure_refilter',
                    metrics={'pLDDT': 92.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0},
                    artifacts={'pdb_path': str(root / 'parent.pdb')})
    parent = annotate_output_identity(parent, target_pdb=root / 'target.pdb', target_chains=['A'])
    parent = replace(parent, bins={**parent.bins, **record_binding(resolve(STRUCTURAL_BINDER_PROFILE)),
        "observation_profile": STRUCTURAL_BINDER_PROFILE, "canonical_primary": "true",
        "evaluation_status": "complete", "canonical_evaluation_class": "strict"})
    evaluation = replace(adapters.parse_output(root, context)[0], gpu_h=0.25)
    failure = replace(evaluation, result_id='failed_esm', exit_status='nonzero_exit', metrics={}, gpu_h=0.2, bins={**evaluation.bins, 'failure_category': 'oom', 'failure_excerpt': 'OutOfMemoryError during folding'})
    rows = [parent, evaluation, failure]
    block = evaluation_feedback(rows)
    group = block['protocols'][0]
    assert group['verified_sequence_count'] == 1
    assert sum(group['failures']['by_category'].values()) == 1 and group['recorded_gpu_h'] == pytest.approx(0.45)
    assert group['examples'][0]['canonical_strict'] is True
    assert 'allocation_credit' not in block
    evidence = reduce_evidence(tick_id='t1', target_id='toy', target_class='protein', elapsed_wall_h=1, remaining_wall_h=4, pending_children=0, recorded_gpu_h_total=0.55, all_results=rows, window_results=rows, run_su_count=0, run_su_count_delta=0, duplicate_fraction=None, near_miss_count=0, top_bin_share=None)
    assert evidence.run_su_count == 0
    assert evidence.independent_evaluations == block
    evidence = assert_current_feedback_lookup(root, rows, evidence, monkeypatch)
    for allowed in (planner._allowed_evidence_refs(evidence, []), supervisor._allowed_evidence_refs(evidence, [], [])):
        assert 'parent1' in allowed and evaluation.result_id in allowed and ('failed_esm' in allowed)
        assert 'fabricated_esm_result' not in allowed

def test_independent_model_summary_separates_protocols_and_deduplicates_records(completed):
    from trex.methods.evidence import evaluation_feedback
    (root, _, context) = completed
    row = replace(adapters.parse_output(root, context)[0], gpu_h=0.25)
    other = replace(row, result_id='other_protocol', bins={**row.bins, 'scoring_protocol_sha256': 'different'})
    summary = evaluation_feedback([row, row, other])
    assert len(summary['protocols']) == 2
    assert sum((group['recorded_gpu_h'] for group in summary['protocols'])) == 0.5
    assert all((group['verified_sequence_count'] == 1 for group in summary['protocols']))

@pytest.mark.parametrize('row', [{'is_antibody': True, 'cdr_distogram_iptm_proxy': float('nan')}, {'is_antibody': False, 'cdr_distogram_iptm_proxy': float('nan'), 'final_loss': float('nan')}, {'is_antibody': False, 'cdr_distogram_iptm_proxy': float('inf')}])
def test_critic_nonfinite_scientific_values_still_fail(tmp_path, row):
    from trex.methods.worker import _critic_report
    with pytest.raises(ValueError, match='Out of range float'):
        write_json(tmp_path / 'critic.json', _critic_report(row))
    assert not (tmp_path / 'critic.json').exists()

@pytest.mark.parametrize('defect', [None, 'sequence', 'count', 'aggregation'])
def test_guideflip_preserves_ensemble_and_uses_first_pose(tmp_path, defect):
    from trex.methods.worker import _guideflip_pose
    from trex.methods.contracts import read_protein
    first = pdb_file(tmp_path / 'single.pdb')
    atoms = '\n'.join((line for line in first.read_text().splitlines() if not line.startswith(('END', 'MODEL')))) + '\n'
    pieces = []
    for i in range(1, 6):
        model_atoms = atoms
        if defect == 'sequence' and i == 3:
            model_atoms = model_atoms.replace('LYS', 'ALA')
        pieces.append(f'MODEL     {i:4d}\n' + model_atoms + 'ENDMDL\n')
    ensemble = tmp_path / 'native.pdb'
    ensemble.write_text(''.join(pieces) + 'END\n')
    original = ensemble.read_bytes()
    report = {'model_count': 4 if defect == 'count' else 5, 'score_aggregation': 'best' if defect == 'aggregation' else 'five_model_mean'}
    if defect:
        with pytest.raises(ValueError, match='ensemble'):
            _guideflip_pose(tmp_path, ensemble, 'AHH', 'KG', report, 0)
        assert not (tmp_path / 'guideflip_af2_first_0.pdb').exists()
    else:
        (selected, metadata) = _guideflip_pose(tmp_path, ensemble, 'AHH', 'KG', report, 0)
        assert ensemble.read_bytes() == original
        assert metadata['native_af2_model_count'] == 5
        assert metadata['canonical_pose_model_serial'] == 1
        assert metadata['native_metric_aggregation'] == 'five_model_mean'
        assert metadata['native_af2_ensemble'] == 'native.pdb'
        assert [a.coord.tolist() for a in read_protein(selected).get_atoms()] == [a.coord.tolist() for a in read_protein(first).get_atoms()]

def test_native_completion_counters_are_not_quality_or_progress(monkeypatch):
    from trex.evidence_reducer import _record_advisory_scores, _summarize_advisory_scores
    adapter = adapters.create_adapter('esmfold2_design')
    monkeypatch.setattr('trex.backend_extensions.get_backend_adapter', lambda family: adapter)
    row = record('count-check', method_family='esmfold2_design', metrics={'esmfold2_design_hero_iptm': 0.75, 'esmfold2_design_final_loss': 0.1, 'esmfold2_design_completed_critics': 19})
    scores = _record_advisory_scores(row)
    assert scores == {'hero_iptm': 0.75, 'final_loss': 0.1}
    assert row.metrics['esmfold2_design_completed_critics'] == 19
    summary = _summarize_advisory_scores({k: [v] for (k, v) in scores.items()}, family=adapter.family)
    assert summary['hero_iptm']['direction'] == 'increase'
    assert summary['final_loss']['direction'] == 'decrease'


@pytest.mark.parametrize("recorded_protocol", [False, True])
def test_accounting_only_settlement_keeps_cost_without_failure_feedback(
        completed, monkeypatch, recorded_protocol):
    from trex.evidence_reducer import reduce_evidence
    from trex.execution.result_processing import create_synthetic_result_record
    from trex.methods.evidence import evaluation_feedback

    root, _, context = completed
    evaluation = replace(adapters.parse_output(root, context)[0], gpu_h=.30)
    failure = replace(evaluation, result_id="actual_timeout", exit_status="timeout",
                      metrics={}, gpu_h=.10,
                      bins={**evaluation.bins, "failure_category": "timeout",
                            "failure_excerpt": "Synthetic real-evaluation timeout"})
    settlement = create_synthetic_result_record(
        candidate=candidate(context.method_family, candidate_id=context.candidate_id,
                            parent_result_id=evaluation.parent_ids[1]), target_id=evaluation.target_id,
        parent_ids=list(evaluation.parent_ids), tick_id="qualification",
        return_code=0, elapsed_gpu_hours=.02, refilter_role="",
        refilter_source_family="", created_at_epoch_seconds=100.)
    settlement = replace(settlement, bins={**settlement.bins, "accounting_only": "1"})
    if recorded_protocol:
        settlement = replace(settlement, bins={**settlement.bins, **{
            key: value for key, value in evaluation.bins.items()
            if key in ("scoring_protocol_sha256", "target_sequence_sha256", "critic_usage")}})
    assert settlement.exit_status == "no_artifacts"
    rows = [evaluation, failure, settlement]
    feedback = evaluation_feedback(rows)
    groups = feedback["protocols"]
    assert sum(group["recorded_gpu_h"] for group in groups) == pytest.approx(.42)
    assert sum(group["completed_evaluations"] for group in groups) == 1
    assert sum(sum(group["failures"]["by_category"].values()) for group in groups) == 1
    failures = [row for group in groups for row in group["failures"]["examples"]]
    assert [row["result_id"] for row in failures] == [failure.result_id]
    assert failure.result_id in feedback["evidence_refs"]
    assert settlement.result_id not in feedback["evidence_refs"]
    assert any(group["metrics"] for group in groups)
    evidence = reduce_evidence(
        tick_id="t1", target_id="toy", target_class="protein", elapsed_wall_h=1,
        remaining_wall_h=4, pending_children=0, recorded_gpu_h_total=.42,
        all_results=rows, window_results=rows, run_su_count=0, run_su_count_delta=0,
        duplicate_fraction=None, near_miss_count=0, top_bin_share=None)
    assert evidence.independent_evaluations == feedback
    assert_current_feedback_lookup(root, rows, evidence, monkeypatch)
    assert settlement.gpu_h == .02 and settlement.bins["accounting_only"] == "1"
