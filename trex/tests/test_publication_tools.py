from __future__ import annotations
from trex.schemas import ActionCandidate
from trex.schemas import ActionCandidate
import hashlib
import importlib.util
import json
import re
import sys
import warnings
from pathlib import Path
import pytest
from trex.analysis import campaign_summary, decision_trace, main as analysis_main, validate_archive
from trex.archive import Archive
from trex.schemas import ActionCandidate, PanelSelection, ResultRecord, HypothesisCard, LaunchDecision, DispatchRecord, to_jsonable
from trex.candidate_hypotheses import hypothesis_ref
from trex.identity import archive_uuid
from trex.archive_schema import archive_layout
from trex.tests.fixtures.cluster_paths import unavailable_cluster_paths

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(''.join((json.dumps(row) + '\n' for row in rows)))

def _archive_result(result_id: str, parent_ids: list[str]) -> ResultRecord:
    return ResultRecord(result_id=result_id, parent_ids=list(parent_ids), target_id='target', method_family='test_backend',  metrics={},   gpu_h=0.0, exit_status='ok')

def test_campaign_summary_uses_worker_wall_denominator(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / 'result_records.jsonl', [{'result_id': 'r1', 'target_id': 'T', 'method_family': 'complexa_beam', 'exit_status': 'ok'}])
    _write_jsonl(tmp_path / 'evidence_summaries.jsonl', [{'tick_id': 'tick_001', 'target_id': 'T', 'state_label': 'productive', 'strict_count': 8, 'run_su_count': 6, 'worker_wall_gpu_count': 3, 'allocated_worker_gpu_h_total': 12.0, 'recorded_gpu_h_total': 7.0, 'charged_gpu_h_total': 16.0, 'foldseek_su_status': 'ok', 'foldseek_su_coverage': 1.0, 'structure_dedup_scope': 'binder_chain'}])
    _write_jsonl(tmp_path / 'llm_call_records.jsonl', [{'role': 'planner', 'tokens_in': 100, 'tokens_out': 20, 'latency_s': 1.5, 'parse_status': 'ok', 'fallback_triggered': False}])
    _write_jsonl(tmp_path / 'dispatch_records.jsonl', [{'candidate_id': 'c1', 'status': 'started', 'method_family': 'complexa_beam', 'supervisor_mode': 'exploit'}])
    summary = campaign_summary(tmp_path)
    assert summary['schema'] == 'trex.analysis-summary'
    assert summary['endpoint']['structure_unique_successes_tm_live'] == 6
    assert summary['budget']['allocated_worker_gpu_h_total'] == 12.0
    assert summary['endpoint']['run_su_per_allocated_worker_gpu_h_total'] == 0.5
    assert 'charged_gpu_h_informational' not in summary['budget']
    assert summary['llm_usage']['tokens_in'] == 100

def test_campaign_summary_distinguishes_raw_and_operator_dispatch_outcomes(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / 'dispatch_records.jsonl', [{'dispatch_id': 'started', 'status': 'started'}, {'dispatch_id': 'parse', 'status': 'parse_failed'}, {'dispatch_id': 'stale_prefetch_tick_candidate', 'status': 'dispatch_failed', 'system_reason': 'stale scientific prefetch: evidence changed'}, {'dispatch_id': 'dispatch_deferred_tick_candidate', 'status': 'dispatch_deferred', 'system_reason': 'high_cost_inflight_cap: one high-cost action is active'}, {'dispatch_id': 'backend_launch_failure', 'status': 'dispatch_failed', 'system_reason': 'OSError: executable unavailable'}])
    summary = campaign_summary(tmp_path)
    assert summary['dispatch_status'] == {'dispatch_failed': 2, 'dispatch_deferred': 1, 'parse_failed': 1, 'started': 1}
    assert summary['dispatch_outcome'] == {'cancelled_before_start': 1, 'dispatch_deferred': 1, 'dispatch_failed': 1, 'parse_failed': 1, 'started': 1}

def test_archive_validation_accepts_system_origins_but_warns_on_unknown_hypothesis(tmp_path: Path) -> None:
    feasibility = {'backend_healthy': True, 'runtime_bucket_id': 'runtime', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    archive = Archive(tmp_path)
    archive.append(ActionCandidate(candidate_id='system-candidate', parent_result_id=None, method_family='test_backend', config_delta={}, hypothesis_refs=[]))
    missing = HypothesisCard('missing-hypothesis', 1, 'Exact missing source', [])
    archive.append(ActionCandidate(candidate_id='broken-candidate', parent_result_id=None, method_family='test_backend', config_delta={}, hypothesis_refs=[hypothesis_ref(missing, archive_id=archive_uuid(archive.root, create=True))]))
    report = validate_archive(tmp_path)
    hypothesis_warnings = [warning for warning in report['warnings'] if 'unknown hypothesis_id' in warning]
    assert hypothesis_warnings == ["action_candidates.jsonl references unknown hypothesis_id values: ['missing-hypothesis']"]

def test_archive_validation_detects_duplicate_result_ids(tmp_path: Path) -> None:
    row = {'result_id': 'same', 'target_id': 'T'}
    _write_jsonl(tmp_path / 'result_records.jsonl', [row, row])
    report = validate_archive(tmp_path)
    assert not report['ok']
    assert any(('duplicate result_id' in item for item in report['errors']))

def test_archive_validation_accepts_minimal_typed_archive(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / 'result_records.jsonl', [{'result_id': 'r1', 'parent_ids': [], 'target_id': 'T', 'method_family': 'complexa_beam', 'metrics': {}, 'gpu_h': 0.0, 'exit_status': 'ok'}])
    (tmp_path / 'run_provenance.json').write_text(json.dumps({'source': {'tree_sha256': 'a'}, 'target': {'pdb_sha256': 'b'}, 'model': {'content_sha256': 'c'}}))
    report = validate_archive(tmp_path)
    assert report['ok'], report
    assert report['typed_record_counts']['result_records.jsonl'] == 1

def test_decision_trace_joins_auditable_fields(tmp_path: Path) -> None:
    archive = Archive(tmp_path, target_id='T')
    origin = archive_uuid(archive.root, create=True)
    _write_jsonl(tmp_path / 'evidence_summaries.jsonl', [{'tick_id': 'tick_001', 'target_id': 'T', 'state_label': 'near_miss', 'diagnostic_metric_stats': {'ipTM': {'median_raw': 0.6, 'p25_raw': 0.6, 'p75_raw': 0.6, 'source_families': {'complexa_beam': 3}}}, 'strict_count': 0, 'run_su_count': 0}])
    card = HypothesisCard('h1', 1, 'Improve the interface', ['e1'],
        proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {'sampling_temp': 0.1}}])
    candidate = ActionCandidate('c1', [hypothesis_ref(card, archive_id=origin)], None,
        'proteinmpnn_redesign', {'sampling_temp': 0.1})
    archive.append(card)
    archive.append(candidate)
    _write_jsonl(tmp_path / 'supervisor_decisions.jsonl', [{'tick_id': 'tick_001', 'mode_mixture': {'rescue': 1.0}, 'fallback_used': False}])
    archive.append(LaunchDecision('launch1', 'tick_001', 'c1', 'selected', 'rescue', None))
    archive.append(DispatchRecord('dispatch1', 'tick_001', 'c1', 'started',
        method_family='proteinmpnn_redesign', launch_id='launch1'))
    trace = decision_trace(tmp_path, limit=1)
    assert trace[0]['schema'] == 'trex.decision-trace-entry'
    assert 'ipTM[src=complexa_beam:3]:increase' in trace[0]['computed_diagnostic_summary']
    assert 'median=0.6' in trace[0]['computed_diagnostic_summary']
    assert trace[0]['hypotheses'][0]['hypothesis_id'] == 'h1'
    assert trace[0]['launches'][0]['family'] == 'proteinmpnn_redesign'
    assert trace[0]['dispatches'][0]['outcome'] == 'started'


def test_local_markdown_links_resolve() -> None:
    root = Path(__file__).resolve().parents[2]
    missing: list[str] = []
    unmounted: list[str] = []
    documents = list(root.glob('*.md')) + [root / 'external/README.md']
    for directory in ('docs', 'examples', 'benchmarks', '.github'):
        documents.extend((root / directory).rglob('*.md'))
    for document in documents:
        for destination in re.findall('\\]\\(([^)]+)\\)', document.read_text()):
            (target, _, anchor) = destination.strip().partition('#')
            if target.startswith(('http://', 'https://', 'mailto:')):
                continue
            resolved = (document.parent / target).resolve() if target else document
            if not resolved.exists():
                if target.startswith('/') and unavailable_cluster_paths([target]):
                    unmounted.append(f'{document.relative_to(root)} -> {destination}')
                    continue
                missing.append(f'{document.relative_to(root)} -> {destination}')
                continue
            if anchor and resolved.suffix == '.md':
                anchors: set[str] = set()
                occurrences: dict[str, int] = {}
                in_fence = False
                for line in resolved.read_text().splitlines():
                    if line.lstrip().startswith(('```', '~~~')):
                        in_fence = not in_fence
                    if in_fence:
                        continue
                    heading = re.match('^#{1,6}\\s+(.+?)\\s*#*\\s*$', line)
                    if heading:
                        slug = re.sub('[^\\w\\- ]', '', heading[1].lower()).replace(' ', '-')
                        count = occurrences.get(slug, 0)
                        occurrences[slug] = count + 1
                        anchors.add(f'{slug}-{count}' if count else slug)
                if anchor not in anchors:
                    missing.append(f'{document.relative_to(root)} -> missing anchor {destination}')
    if unmounted:
        warnings.warn(f'{len(unmounted)} absolute link(s) into cluster storage not checked on this host: ' + '; '.join(unmounted))
    assert missing == []

def test_distribution_hygiene_rejects_cached_external_and_private_members() -> None:
    root = Path(__file__).resolve().parents[2]
    path = root / 'scripts/check_distribution.py'
    spec = importlib.util.spec_from_file_location('trex_distribution_check', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    allowed = ['external/README.md', 'external/patches/dependencies.patch', 'trex/data/external/patches/dependencies.patch', 'trex/tests/test_archive.py']
    forbidden = ['internal/review.md', 'audit/run.log', 'reviews/notes.md', 'docs/internal/checks.md', 'external/BindCraft/README.md', 'external/OtherBackend/docs/setup.md', '.env', '.env.assets', '.env.example', '.venv-serving/bin/python', 'slurm_logs/job.out', 'trex/__pycache__/archive.pyc', '../private.key']
    assert module.unexpected_members(allowed, wheel=False) == []
    assert module.unexpected_members(allowed + forbidden, wheel=False) == forbidden
    assert module.unexpected_members(allowed, wheel=True) == ['trex/tests/test_archive.py']

def test_package_version_matches_project_metadata_and_citation() -> None:
    import yaml
    import trex
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip('tomli')
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / 'pyproject.toml').read_text())['project']['version']
    citation = yaml.safe_load((root / 'CITATION.cff').read_text())['version']
    assert trex.__version__ == project == str(citation)

def test_skip_budget_check_counts_skips_and_fails_only_above_the_budget(tmp_path, capsys) -> None:
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('trex_skip_budget', root / 'scripts/check_test_skips.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = tmp_path / 'junit.xml'
    report.write_text('<testsuites><testsuite name="pytest" tests="3" skipped="2"><testcase classname="a" name="ran"/><testcase classname="a" name="one"><skipped message="storage not mounted"/></testcase><testcase classname="b" name="two"><skipped message="storage not mounted"/></testcase></testsuite></testsuites>')
    assert module.skipped(report) == [('a::one', 'storage not mounted'), ('b::two', 'storage not mounted')]
    assert module.main([str(report)]) == 0
    assert module.main([str(report), '--max-skipped', '2']) == 0
    capsys.readouterr()
    assert module.main([str(report), '--max-skipped', '1']) == 1
    assert '2  storage not mounted' in capsys.readouterr().err






def test_archive_validation_rejects_incomplete_current_prompt_provenance(tmp_path: Path) -> None:
    (tmp_path / 'run_provenance.json').write_text(json.dumps({'schema': 'trex.run-provenance', 'source': {'tree_sha256': 'source'}, 'target': {'pdb_sha256': 'target'}, 'model': {'content_sha256': 'model'}, 'prompts': {'roles': {'planner': {'system_prompt_sha256': 'a' * 64}}}}))
    report = validate_archive(tmp_path)
    assert not report['ok']
    assert any(('prompts.roles.supervisor.system_prompt_sha256' in error for error in report['errors']))
    assert any(('prompts.roles.critic.system_prompt_sha256' in error for error in report['errors']))

@pytest.mark.parametrize('schema', ['retired_run_provenance_v1', 'trex.run-provenance.invalid'],
                         ids=['retired_provenance_schema', 'unknown_provenance_schema'])
def test_archive_validation_rejects_unsupported_provenance_schema(tmp_path: Path, schema) -> None:
    (tmp_path / 'run_provenance.json').write_text(json.dumps({'schema': schema, 'source': {'tree_sha256': 'source'}, 'target': {'pdb_sha256': 'target'}, 'model': {'content_sha256': 'model'}}))
    report = validate_archive(tmp_path)
    assert not report['ok']
    assert any(('unsupported provenance schema' in error for error in report['errors']))

def test_archive_validation_handles_non_object_provenance(tmp_path: Path) -> None:
    (tmp_path / 'run_provenance.json').write_text('[]\n')
    report = validate_archive(tmp_path)
    assert not report['ok']
    assert any(('provenance root' in error for error in report['errors']))

def test_archive_layout_exposes_fields_and_join_keys() -> None:
    payload = archive_layout()
    streams = {row['file_name']: row for row in payload['streams']}
    assert 'schema_version' not in payload
    assert 'polymorphic' in payload['lineage_semantics']
    assert 'candidate_id' in payload['lineage_semantics']
    assert streams['runtime_buckets.jsonl']['primary_key'] == ['bucket_id']
    assert streams['launch_decisions.jsonl']['join_keys'] == ['tick_id', 'candidate_id', 'launch_id']
    result_fields = {row['name']: row for row in streams['result_records.jsonl']['fields']}
    assert result_fields['result_id']['required'] is True
    assert result_fields['bins']['required'] is False
    assert {'source_stream': 'dispatch_records.jsonl', 'source_field': 'launch_id', 'target_stream': 'launch_decisions.jsonl', 'target_field': 'launch_id'} in payload['relationships']
    assert {'source_stream': 'result_records.jsonl', 'source_field': 'parent_ids', 'target_stream': 'action_candidates.jsonl', 'target_field': 'candidate_id'} in payload['relationships']
    fields_by_stream = {name: {field['name'] for (key, rows) in stream.items() if key == 'fields' or key.endswith('_fields') for field in rows} for (name, stream) in streams.items()}
    for stream in streams.values():
        for field_name in stream['primary_key'] + stream['join_keys']:
            if '.' in field_name:
                assert field_name == 'intent_contract.primary_comparison_ref'
                assert 'intent_contract' in fields_by_stream[stream['file_name']]
            else:
                assert field_name in fields_by_stream[stream['file_name']]
    for relationship in payload['relationships']:
        if '.' in relationship['source_field']:
            assert relationship['source_field'] == 'intent_contract.primary_comparison_ref.local_id'
            assert 'intent_contract' in fields_by_stream[relationship['source_stream']]
            assert 'archive_id' in relationship['join_condition']
            assert 'row_sha256' in relationship['join_condition']
        else:
            assert relationship['source_field'] in fields_by_stream[relationship['source_stream']]
        assert relationship['target_field'] in fields_by_stream[relationship['target_stream']]

def test_archive_layout_cli_is_machine_readable(capsys) -> None:
    assert analysis_main(['schema', '--json']) == 0
    assert json.loads(capsys.readouterr().out) == archive_layout()

def test_archive_validation_rejects_typed_schema_drift(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / 'result_records.jsonl', [{'result_id': [], 'unexpected_field': True}])
    report = validate_archive(tmp_path)
    assert not report['ok']
    assert report['typed_record_counts']['result_records.jsonl'] == 0
    assert any(('typed schema validation failed' in error for error in report['errors']))
    assert any(("field 'result_id' expected str; got list" in error for error in report['errors']))
    assert any(("unknown fields: ['unexpected_field']" in error for error in report['errors']))

def test_archive_validation_detects_linked_campaign_artifact_tampering(tmp_path: Path) -> None:
    campaign_input = tmp_path / 'campaign_input.yaml'
    campaign_resolved = tmp_path / 'campaign_resolved.json'
    campaign_input.write_text('name: publication-test\n')
    campaign_resolved.write_text('{"campaign": {"name": "publication-test"}}\n')
    input_sha = hashlib.sha256(campaign_input.read_bytes()).hexdigest()
    resolved_sha = hashlib.sha256(campaign_resolved.read_bytes()).hexdigest()
    prompt_roles = {role: {'system_prompt_sha256': character * 64} for (role, character) in (('planner', 'a'), ('supervisor', 'b'), ('critic', 'c'))}
    (tmp_path / 'run_provenance.json').write_text(json.dumps({'schema': 'trex.run-provenance', 'source': {'tree_sha256': 'source'}, 'target': {'pdb_sha256': 'target'}, 'model': {'content_sha256': 'model'}, 'prompts': {'roles': prompt_roles}, 'campaign': {'name': 'publication-test', 'source_sha256': input_sha, 'input_artifact': str(campaign_input), 'input_artifact_sha256': input_sha, 'resolved_artifact': str(campaign_resolved), 'resolved_artifact_sha256': resolved_sha}}))
    assert validate_archive(tmp_path)['ok']
    campaign_input.write_text('name: tampered\n')
    report = validate_archive(tmp_path)
    assert not report['ok']
    assert any(('linked artifact SHA256 mismatch: campaign_input.yaml' in error for error in report['errors']))

def test_analysis_cli_has_human_and_machine_readable_trace(tmp_path: Path, capsys) -> None:
    _write_jsonl(tmp_path / 'evidence_summaries.jsonl', [{'tick_id': 'tick001', 'target_id': 'target', 'state_label': 'low_evidence', 'strict_count': 0, 'run_su_count': 0}])
    assert analysis_main(['trace', '--archive-root', str(tmp_path)]) == 0
    assert 'tick001: state=low_evidence' in capsys.readouterr().out
    assert analysis_main(['trace', '--archive-root', str(tmp_path), '--json']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['schema'] == 'trex.decision-trace'
    assert payload['entries'][0]['schema'] == 'trex.decision-trace-entry'

def test_analysis_cli_rejects_missing_archive_without_creating_it(tmp_path: Path, capsys) -> None:
    missing = tmp_path / 'missing'
    assert analysis_main(['summary', '--archive-root', str(missing)]) == 2
    assert 'archive root is not a directory' in capsys.readouterr().err
    assert not missing.exists()

def test_archive_validation_classifies_lineage_and_rejects_broken_panel(tmp_path: Path) -> None:
    archive = Archive(tmp_path)
    archive.append(_archive_result('r0', []))
    archive.append(_archive_result('same', []))
    archive.append(_archive_result('child', ['candidate', 'r0', 'same', 'external']))
    feasibility = {'backend_healthy': True, 'runtime_bucket_id': 'runtime', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    for candidate_id in ('candidate', 'same'):
        archive.append(ActionCandidate(candidate_id=candidate_id, hypothesis_refs=[], parent_result_id=None, method_family='test_backend', config_delta={}))
    archive.append(PanelSelection(panel_id='panel', K=1, selected_ids=['missing-result'], pareto_audit=[], diversity_bins={}, hard_gate_failures=[], calibration_ref='test', panel_value=0.0))
    report = validate_archive(tmp_path)
    assert not report['ok']
    assert report['lineage_references'] == {'total': 4, 'candidate_only': 1, 'result_only': 1, 'ambiguous': 1, 'external_or_unknown': 1, 'external_or_unknown_examples': ['external']}
    assert any(('panel_selections.jsonl references unknown result_id' in error for error in report['errors']))

def test_archive_validation_rejects_duplicate_stable_event_ids(tmp_path: Path) -> None:
    row = {'launch_id': 'duplicate-launch', 'tick_id': 'tick001', 'candidate_id': 'candidate', 'status': 'launched', 'resource_class_concrete': {'class': 'low'}, 'why': 'test'}
    _write_jsonl(tmp_path / 'launch_decisions.jsonl', [row, row])
    report = validate_archive(tmp_path)
    assert not report['ok']
    assert any(('duplicate launch_id' in error for error in report['errors']))

def test_decision_trace_fails_closed_on_ambiguous_candidate_join(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / 'evidence_summaries.jsonl', [{'tick_id': 'tick001', 'target_id': 'target', 'state_label': 'low_evidence', 'strict_count': 0, 'run_su_count': 0}])
    _write_jsonl(tmp_path / 'action_candidates.jsonl', [{'candidate_id': 'same', 'method_family': 'first'}, {'candidate_id': 'same', 'method_family': 'second'}])
    _write_jsonl(tmp_path / 'launch_decisions.jsonl', [{'tick_id': 'tick001', 'candidate_id': 'same', 'status': 'launched'}])
    trace = decision_trace(tmp_path, limit=1)
    joined = trace[0]['launches'][0]
    assert joined['candidate_join_status'] == 'ambiguous'
    assert joined['candidate_match_count'] == 2
    assert joined['family'] is None

def test_evaluator_runner_files_detect_source_changes(tmp_path, monkeypatch):
    """Actual evaluator provenance hashes every current runner source it records."""
    import shutil
    from trex import af2_observation
    root = Path(af2_observation.__file__).parent
    recorded = af2_observation.evaluator_runner_files()
    assert set(recorded) == {
        "af2_refilter_runner.py", "af2_observation.py", "af2_protocol.py",
        "af2_chain_identity.py", "campaign_profiles.py", "file_memo.py",
    }
    for name in recorded:
        shutil.copy2(root / name, tmp_path / name)
    monkeypatch.setattr(af2_observation, "__file__", str(tmp_path / "af2_observation.py"))
    assert af2_observation.evaluator_runner_files() == recorded
    helper = tmp_path / "af2_chain_identity.py"
    helper.write_text(helper.read_text() + "\nSOURCE_CHANGE_PROBE = True\n")
    changed = af2_observation.evaluator_runner_files()
    assert changed[helper.name] != recorded[helper.name]
    assert {name: value for name, value in changed.items() if name != helper.name} == {
        name: value for name, value in recorded.items() if name != helper.name
    }


def test_archive_validation_accepts_a_call_without_token_counts(tmp_path: Path) -> None:
    """A call cut at the planning deadline has no provider usage; its counts are unknown, not zero."""
    from trex.schemas import LLMCallRecord
    archive = Archive(tmp_path)
    archive.append(LLMCallRecord(call_id='cut', tick_id='tick020', role='supervisor', model='fixture', model_digest=None,
                                 prompt_hash='1' * 16, latency_s=9.8, tokens_in=None, tokens_out=None,
                                 parse_status='call_error', abstain=False, fallback_triggered=False))
    report = validate_archive(tmp_path)
    assert not [error for error in report['errors'] if 'tokens_' in error], report['errors']
    assert campaign_summary(tmp_path)['llm_usage']['unknown_input_token_calls'] == 1
