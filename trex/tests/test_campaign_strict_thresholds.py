"""Run-specific numerical policy; baseline, concurrent consumers and provenance."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
import math

import pytest
pass

from trex.tests.fixtures.binder_aligned_report import report  # noqa: F401; synthetic audited-array fixture
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401

from trex.evaluation_policy import (baseline, resolve, from_document, validate_binding,
    validate_worker_binding, record_binding, record_policy, records_policy)
from trex.schemas import ResultRecord, to_jsonable
from trex.success_criteria import is_strict_success, STRICT_SUCCESS
from trex.structural_progress import progress
from trex.evidence.attribution import is_canonical_su_record


def policy(**values):
    return resolve('canonical_af2_binder_aligned', values)


def record(selected, *, metrics=None, label=None):
    metrics = metrics or {'pLDDT': 91., 'iPAE': .21, 'binder_scRMSD': 1.45}
    strict = is_strict_success(metrics, policy=selected.values)
    return ResultRecord('r', [], 'target', 'structure_refilter',  metrics,   .01, 'ok',
        bins={'observation_profile': 'canonical_af2_binder_aligned', 'canonical_primary': 'true',
              'evaluation_status': 'complete', 'canonical_evaluation_class': label or ('strict' if strict else 'valid_nonstrict'),
              **record_binding(selected)})


@pytest.mark.parametrize('profile', ['canonical_af2_target_aligned', 'canonical_af2_binder_aligned'])
def test_missing_and_explicit_baseline_are_exactly_the_same(profile):
    old = resolve(profile)
    explicit = resolve(profile, {'pLDDT': 90., 'iPAE': {'numerator': 7, 'denominator': 31}, 'binder_scRMSD': 1.5})
    assert old.document() == explicit.document()
    assert record_binding(explicit) == {'evaluation_policy': json.dumps(
        explicit.document(), sort_keys=True, separators=(',', ':'), allow_nan=False)}
    assert from_document(explicit.document()) == old


@pytest.mark.parametrize('values', [True, [], {'unknown': 1}, {'pLDDT': True}, {'pLDDT': 101},
    {'pLDDT': -1}, {'iPAE': 7}, {'iPAE': math.nan}, {'binder_scRMSD': math.inf},
    {'binder_scRMSD': '1.5'}, {'iPAE': {'numerator': 7, 'denominator': 0}}])
def test_invalid_authoring_fails_before_execution(values):
    with pytest.raises(ValueError):
        resolve('canonical_af2_binder_aligned', values)


def test_only_authored_axes_change_and_hash_detects_tampering():
    selected = policy(pLDDT=93.)
    assert selected.values.axes[1:] == baseline().axes[1:]
    config = {'observation_profile': selected.observation_profile, 'resolved_evaluation_policy': selected.document()}
    assert validate_binding(config, selected.observation_profile) == selected
    damaged = deepcopy(config)
    damaged['resolved_evaluation_policy']['axes']['iPAE']['threshold'] = .4
    with pytest.raises(ValueError):
        validate_binding(damaged, selected.observation_profile)
    damaged = deepcopy(config)
    damaged['resolved_evaluation_policy']['axes']['binder_scRMSD']['operator'] = 'le'
    with pytest.raises(ValueError):
        validate_binding(damaged, selected.observation_profile)


def test_frozen_worker_binding_and_evaluation_identity_are_isolated(tmp_path):
    a, b = policy(pLDDT=85., binder_scRMSD=2.), policy(pLDDT=95., binder_scRMSD=1.)
    for n, selected in enumerate((a, b)):
        path = tmp_path / f'{n}.json'
        path.write_text(json.dumps({'observation_profile': selected.observation_profile,
                                   'resolved_evaluation_policy': selected.document()}))
        assert validate_worker_binding(selected.observation_profile, path) == selected
    assert a.document()['sha256'] != b.document()['sha256']


def test_concurrent_record_consumers_use_their_own_policy(monkeypatch):
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned')
    before = dict(STRICT_SUCCESS)
    loose = record(policy(pLDDT=85., iPAE=.3, binder_scRMSD=2.))
    tight = record(policy(pLDDT=95., iPAE=.2, binder_scRMSD=1.))
    def consume(r):
        row = to_jsonable(r)
        return (is_strict_success(r.metrics, policy=record_policy(r)),
                progress(row)['structural_strict_hit'], is_canonical_su_record(r))
    with ThreadPoolExecutor(max_workers=4) as workers:
        outcomes = list(workers.map(consume, [loose, tight] * 20))
    assert outcomes == [(True, True, True), (False, False, False)] * 20
    assert STRICT_SUCCESS == before
    assert records_policy([loose]) == record_policy(loose)
    with pytest.raises(ValueError, match='different evaluation policies'):
        records_policy([loose, tight])


def test_custom_exclusive_boundary_and_label_conflict(monkeypatch):
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned')
    selected = policy(pLDDT=85., iPAE=.3, binder_scRMSD=2.)
    equality = {'pLDDT': 85., 'iPAE': .3, 'binder_scRMSD': 2.}
    row = record(selected, metrics=equality)
    out = progress(to_jsonable(row))
    assert out['status'] == 'valid_nonstrict'
    assert out['axes']['binder_scRMSD']['exclusive_boundary_unmet']
    assert out['axes']['pLDDT']['threshold'] == 85.
    assert progress(to_jsonable(replace(row, bins={**row.bins, 'canonical_evaluation_class': 'strict'})))['status'] == 'label_value_conflict'


def test_equal_numbers_do_not_merge_different_metric_profiles():
    first = policy(pLDDT=95.)
    second = resolve('canonical_af2_target_aligned', {'pLDDT': 95.})
    assert first.values == second.values
    with pytest.raises(ValueError, match='different evaluation policies'):
        records_policy([record(first), record(second)])
    with pytest.raises(ValueError, match='different evaluation policies'):
        records_policy([record(second)], first)


def test_prompt_policy_and_raw_assessment_share_custom_values_with_legend(ready_current_campaign, tmp_path):
    from trex.archive import Archive
    from trex.execution import campaign_runtime as runtime
    from trex.execution.tranche_controller import TrancheController
    from trex.planner import build_user_prompt
    from trex.decision_context import progress_legend
    original, evidence, _, _ = ready_current_campaign
    selected = policy(pLDDT=95., iPAE=.2, binder_scRMSD=1.)
    config = deepcopy(original.config)
    config['resolved_evaluation_policy'] = selected.document()
    adapter = TrancheController(Archive(tmp_path / 'custom_policy_archive'), target=original.target,
        target_pdb=original.target_pdb, config=config)
    evidence = replace(evidence, resolved_evaluation_policy=selected.document(), task_context={})
    evidence.design_examples.append({'metrics': {'pLDDT': 91., 'iPAE': .21, 'binder_scRMSD': 1.45}})
    evidence = runtime.project_evidence(adapter, evidence, actions=[], classified_results=[], spawning_actions={}, slots=1)
    view = json.loads(build_user_prompt(evidence, [], []))
    assert view['task_context']['resolved_evaluation_policy']['axes']['pLDDT']['threshold'] == 95.
    assert progress_legend('structural_campaign', selected.values)['axes']['iPAE']['threshold'] == .2


def test_legacy_role_clause_cannot_override_the_canonical_numeric_policy(monkeypatch):
    from trex.evaluation_policy import prompt_thresholds
    # The exact clause is input data for the numeric helper.
    original = 'Official strict gate is pLDDT >= 90, iPAE <= 7/31, binder_scRMSD < 1.5.'
    assert 'Official strict gate is pLDDT >= 90' in original
    changed = prompt_thresholds(original, policy(pLDDT=95.))
    assert 'Selected strict gate is pLDDT >= 95' in changed
    assert 'Official strict gate is pLDDT >= 90' not in changed
    assert prompt_thresholds(original, resolve('canonical_af2_binder_aligned')) == original


def test_post_strict_tier_follows_policy_without_changing_other_tiers():
    from trex.proton.admission import classify_parent
    common = {k: True for k in ('campaign_denovo', 'sequence_mapping_valid', 'target_unchanged',
                               'complete_L', 'same_L_profile', 'files_verified')}
    common.update(geometry_status='clear', known_control=False)
    metrics = {'pLDDT': 86., 'ipTM': .85, 'iPAE': .29, 'scRMSD': 1.8}
    selected = policy(pLDDT=85., iPAE=.3, binder_scRMSD=2.)
    opts = dict(metrics=metrics, common=common, qualification={'status': 'qualified'})
    assert classify_parent(**opts)['tier'] == 'PH-P1'
    assert classify_parent(**opts, policy=selected.values)['tier'] == 'PH-P0'


def test_resume_cannot_change_numeric_policy_even_with_the_same_predictor(tmp_path):
    from trex.execution.tranches import TrancheLedger
    from trex.identity import digest
    ledger = TrancheLedger(tmp_path)
    common = dict(total_gpu_h=10., L_cap_gpu_h=.01, target_profile_sha256=digest('target'),
                  evaluator_profile_sha256=digest('same predictor'))
    a, b = policy(pLDDT=85.), policy(pLDDT=95.)
    first = ledger.initialize(**common, evaluation_policy_sha256=a.document()['sha256'])
    assert ledger.initialize(**common, evaluation_policy_sha256=a.document()['sha256']) == first
    for kwargs in ({}, {'evaluation_policy_sha256': b.document()['sha256']}):
        with pytest.raises(ValueError, match='resume'):
            ledger.initialize(**common, **kwargs)


def test_cache_keys_separate_qualification_from_the_unchanged_predictor():
    from trex.identity import digest, af2_evaluation_key
    h = digest('data')
    common = dict(molecule=h, target_profile=dict(sequence_sha256=h, structure_sha256=h, mapping_sha256=h, scope='target'),
                  input_pose_sha256=h, reference_pose_sha256=h, seed=0,
                  audit={key: h for key in ('prepared_features_sha256','prepared_msa_sha256',
                                            'prepared_template_sha256','reference_atom_map_sha256')},
                  evaluator={key: h for key in ('revision_sha256','weights_sha256','settings_sha256')})
    old = deepcopy(common)
    baseline_key = af2_evaluation_key(**common)
    keys = [af2_evaluation_key(**common, evaluation_policy_sha256=p.document()['sha256'])
            for p in (policy(pLDDT=85.), policy(pLDDT=95.))]
    assert len(set([baseline_key, *keys])) == 3
    assert common == old


def test_archive_append_rejects_foreign_labels_without_rewriting_history(tmp_path):
    from trex.archive import Archive
    selected = policy(pLDDT=85., iPAE=.3, binder_scRMSD=2.)
    archive = Archive(tmp_path / 'archive')
    (archive.root / 'tranche_controller_config.json').write_text(json.dumps({
        'observation_profile': selected.observation_profile, 'resolved_evaluation_policy': selected.document()}))
    correct = record(selected)
    archive.append(correct)
    original = (archive.root / 'result_records.jsonl').read_bytes()
    wrong = replace(record(policy()), result_id='wrong')
    with pytest.raises(ValueError, match='no implicit rescoring'):
        archive.append(wrong)
    assert (archive.root / 'result_records.jsonl').read_bytes() == original
    assert next(archive.iter_records(ResultRecord)) == correct


def test_worker_ingestion_preserves_explicit_policy_and_original_choices(tmp_path):
    from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
    from trex.tests.fixtures.result_processing import _candidate, _registry
    from trex.schemas import TargetConstraint
    selected = policy(pLDDT=95.)
    contexts = []
    source = replace(record(selected), metrics={})
    def parser(path, ctx):
        contexts.append(ctx)
        return [source]
    request = WorkerOutputRequest(candidate=_candidate('complexa_beam'), requested_output_directory=tmp_path,
        target=TargetConstraint('target', 'receptor'), tick_id='t1', elapsed_gpu_hours=.01,
        evaluation_policy=selected, runtime_bucket_id='runtime')
    out = process_worker_output(request, parser_registry=_registry(complexa=parser))
    assert contexts[0].evaluation_policy == selected
    result = out.result_records[0]
    assert record_policy(result) == selected.values
    assert result.gpu_h == .01 and source.gpu_h == .01


def test_evidence_reducer_counts_axes_and_strict_under_the_selected_policy(monkeypatch):
    from trex.evidence_reducer import reduce_evidence
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned')
    selected = policy(pLDDT=95., iPAE=.2, binder_scRMSD=1.)
    r = record(selected)
    ev = reduce_evidence(tick_id='t1', target_id='target', target_class='receptor',
        elapsed_wall_h=1., remaining_wall_h=1., pending_children=0, recorded_gpu_h_total=.01,
        all_results=[r], window_results=[r], run_su_count=0, run_su_count_delta=0,
        duplicate_fraction=None, near_miss_count=1, top_bin_share=None,
           policy=selected)
    assert ev.strict_count == 0
    assert ev.axis_stats['pLDDT'].fail_count == 0 and ev.axis_stats['pLDDT'].near_pass_count == 1
    assert ev.axis_stats['pLDDT'].median_deficit == 4.
    assert ev.axis_stats['iPAE'].median_deficit == pytest.approx(.01)
    assert ev.resolved_evaluation_policy == selected.document()


@pytest.mark.parametrize('plddt,expected', [(94., 'strict'), (96., 'valid_nonstrict')])
def test_actual_af2_parser_uses_custom_criteria_on_the_same_verified_coordinates(tmp_path, report, monkeypatch, plddt, expected):
    from trex.output_parsers.af2_refilter import parse_af2_refilter_output
    from trex.output_parsers.types import ParserContext, ParseError
    selected = resolve('canonical_af2_binder_aligned', {'pLDDT': plddt})
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', selected.observation_profile)
    old_arrays = (tmp_path / 'af2_expected_input.json').read_bytes()
    report['resolved_evaluation_policy'] = selected.document()
    report['execution_input']['evaluation_policy_sha256'] = selected.document()['sha256']
    (tmp_path / 'af2_expected_input.json').write_text(json.dumps(report['execution_input']))
    (tmp_path / 'af2_refilter_result.json').write_text(json.dumps(report))
    ctx = ParserContext('target', 'runtime', 'candidate', [], binder_chain='D',
                        target_chains_csv='A,B,C', evaluation_policy=selected)
    parsed = parse_af2_refilter_output(tmp_path, ctx)[0]
    assert parsed.bins['evaluation_status'] == 'complete'
    assert parsed.bins['canonical_evaluation_class'] == expected
    assert parsed.metrics['pLDDT'] == pytest.approx(95.)
    assert record_policy(parsed) == selected.values
    different = resolve(selected.observation_profile, {'pLDDT': 92.})
    with pytest.raises(ParseError, match='differs from the spawning campaign'):
        parse_af2_refilter_output(tmp_path, replace(ctx, evaluation_policy=different))


def test_af2_launch_freezes_the_same_policy_as_its_expected_input(tmp_path, monkeypatch):
    from pathlib import Path
    from trex.backends.af2 import prepare_af2_refilter_launch
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned')
    monkeypatch.setenv('TREX_AF2_PROTOCOL', 'af2_refold')
    source = tmp_path / 'source.pdb'
    source.write_text('read-only fixture bytes')
    selected = policy(pLDDT=95.)
    launch = prepare_af2_refilter_launch(output_dir=tmp_path/'out', parent_pdb=source,
        target_chain='A', binder_chain='B', gpu_id='0', python=Path('/usr/bin/python3'),
        community_root=tmp_path, af2_data_dir=tmp_path, trex_repo_root=tmp_path,
        candidate_id='c', campaign_seed=0, config_delta={}, evaluation_policy=selected)
    expected = json.loads((tmp_path/'out/af2_expected_input.json').read_text())
    assert expected['evaluation_policy_sha256'] == selected.document()['sha256']
    p = Path(launch.argv[launch.argv.index('--evaluation-policy')+1])
    assert from_document(json.loads(p.read_text())) == selected


def test_compact_context_preserves_custom_criteria_without_repeating_the_definition(monkeypatch):
    from trex.tests.fixtures import prompt_growth as growth
    from trex.decision_context import prompt_view, core_view
    from trex.structural_progress import progress
    selected = resolve('canonical_af2_binder_aligned', {'pLDDT': 95.})
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', selected.observation_profile)
    context = growth.build_context(n_rows=80, n_decisions=8, n_failing=0, n_open=0,
                                  n_cards=0, n_groups=1, n_plans=0, n_admitted=0)
    context['resolved_evaluation_policy'] = selected.document()
    for row in context['input_rows']:
        row['metrics'] = {'pLDDT': 91., 'iPAE': .21, 'binder_scRMSD': 1.45}
        row['bins'].update(record_binding(selected), observation_profile=selected.observation_profile,
                           evaluation_status='complete', canonical_primary='true', canonical_evaluation_class='valid_nonstrict')
        row['structural_progress'] = progress(row)
    before = deepcopy(context)
    view = prompt_view(context)
    assert context == before
    assert view['input_row_coverage']['row_legend']['structural_progress']['axes']['pLDDT']['threshold'] == 95.
    displayed_policy = {**selected.document(), 'observation_profile': (selected.observation_profile)}
    assert view['resolved_evaluation_policy'] == displayed_policy
    assert view['input_rows']
    for row in view['input_rows']:
        assert 'evaluation_policy' not in row['bins']
        assert row['bins']['evaluation_policy_sha256'] == selected.document()['sha256']
    assert core_view(view, supervisor=False)['resolved_evaluation_policy'] == displayed_policy
