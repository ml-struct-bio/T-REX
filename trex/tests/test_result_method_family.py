"""ResultRecord uses canonical method-family naming; no other record format is implemented."""
from copy import deepcopy
from dataclasses import fields, replace
import inspect, json
from types import SimpleNamespace
import pytest
from trex import schemas
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.analysis import campaign_summary, validate_archive
from trex.evidence.attribution import resolve_generating_family, index_actions_by_spawned_result
from trex.record_reconstruction import _reconstruct
from trex.schemas import ResultRecord, ActionCandidate, to_jsonable
from trex.tests.fixtures.af2_refilter_strict_basis import _parse_audited
from trex.tests.fixtures.binder_aligned_report import report  # noqa: F401  synthetic audited AF2 report fixture
from trex.success_criteria import is_strict_success
from trex.export_best_n import _MANIFEST_FIELD_ORDER as MANIFEST_FIELDS
NAMES = 'result_id parent_ids target_id method_family metrics gpu_h exit_status bins artifacts tick_id'.split()

def record(family='rfd4_proteina', result_id='R1'):
    return ResultRecord(result_id, [], 'target_A', family,  {},   0.25, 'ok')

def test_current_schema_has_one_canonical_name_without_alias_or_legacy_type():
    row = ResultRecord(result_id='R1', parent_ids=[], target_id='target_A', method_family='rfd4_proteina',  metrics={},   gpu_h=0.25, exit_status='ok')
    assert [f.name for f in fields(ResultRecord)] == NAMES
    assert list(inspect.signature(ResultRecord).parameters) == NAMES
    assert len(fields(ResultRecord)) == 10
    assert row.method_family == 'rfd4_proteina' and (not hasattr(row, 'backend_family'))
    assert not hasattr(schemas, 'LegacyResultRecord')
    assert 'backend_family' not in to_jsonable(row)
    assert not hasattr(row, 'runtime_bucket_id')
    assert 'runtime_bucket_id' not in to_jsonable(row)
    assert not hasattr(row, 'metrics_calibrated')
    assert 'metrics_calibrated' not in to_jsonable(row)
    assert not hasattr(row, 'route_lineage')
    assert 'route_lineage' not in to_jsonable(row)

def test_original_positional_order_defaults_and_nonfamily_values_stay():
    row = record()
    raw = to_jsonable(row)
    assert raw['method_family'] == 'rfd4_proteina'
    assert row.result_id == 'R1' and row.parent_ids == [] and (row.gpu_h == 0.25) and (row.exit_status == 'ok')
    assert row.bins == {} and row.artifacts == {} and (not hasattr(row, "panel_ready")) and (row.tick_id is None)
    assert to_jsonable(ResultRecord(*(raw[name] for name in NAMES))) == raw

def test_only_the_current_json_shape_is_reconstructed():
    row = to_jsonable(record())
    assert 'method_family' in row
    assert to_jsonable(_reconstruct(ResultRecord, row)) == row
    old = dict(row)
    old['backend_family'] = old.pop('method_family')
    with pytest.raises(ValueError):
        _reconstruct(ResultRecord, old)
    with pytest.raises(TypeError):
        ResultRecord(**old)

@pytest.mark.parametrize('family', ['rfd4_proteina', 'complexa_beam', 'bindcraft2', 'structure_refilter', 'observation_protenix', 'proton_pottsmpnn_redesign', 'arcrefine'])
def test_current_archive_and_raw_analysis_agree_on_family(tmp_path, family):
    archive = Archive(tmp_path / 'archive')
    row = record(family)
    archive.append(row)
    path = archive.root / 'result_records.jsonl'
    before = path.read_bytes()
    raw = json.loads(before)
    assert raw['method_family'] == family and 'backend_family' not in raw
    (restored,) = list(archive.iter_records(ResultRecord))
    assert restored.method_family == family and to_jsonable(restored) == raw and (path.read_bytes() == before)
    assert campaign_summary(archive.root)['results_by_family'] == {family: 1}
    report = validate_archive(archive.root)
    assert not any(('unknown fields' in e or 'method_family' in e for e in report['errors'])), report['errors']

def test_descriptive_schema_and_current_export_column_match():
    (stream,) = [s for s in archive_layout()['streams'] if s['file_name'] == 'result_records.jsonl']
    assert [f['name'] for f in stream['fields']] == NAMES
    assert 'legacy_fields' not in stream and 'schema_version' not in stream
    assert 'method_family' in MANIFEST_FIELDS and 'backend_family' not in MANIFEST_FIELDS

@pytest.mark.parametrize('role,expected', [('canonical_score_conversion', 'rfd4_proteina'), ('parent_model_refold', 'structure_refilter')])
def test_family_naming_preserves_real_af2_metrics_and_origin_credit(tmp_path, report, structural_campaign_profile, role, expected):
    # The campaign parser branch: an audited AF2 report (structural_campaign <-> canonical_af2_binder_aligned).
    result = _parse_audited(tmp_path, report, role)
    native = record(result_id='native')
    result = replace(result, parent_ids=['C-eval', 'native'], bins={**result.bins, 'refilter_source': 'native'})
    candidate = ActionCandidate('C-eval', [], 'native', 'structure_refilter', {}, refilter_role=role)
    spawning = index_actions_by_spawned_result([candidate], [native, result])
    assert result.method_family == 'structure_refilter'
    assert resolve_generating_family(result, by_result_id={native.result_id: native, result.result_id: result}, spawning_actions=spawning) == expected
    assert is_strict_success(result.metrics) == (role == 'canonical_score_conversion')
    assert result.bins['refilter_role'] == role

def test_refilter_roles_uses_the_canonical_family_contract():
    from trex.refilter_roles import infer_refilter_role
    row = SimpleNamespace(method_family='structure_refilter', refilter_role='parent_model_refold', intent_contract={})
    assert infer_refilter_role(row) == 'parent_model_refold'
