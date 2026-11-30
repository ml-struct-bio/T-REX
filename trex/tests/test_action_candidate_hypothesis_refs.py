"""Current exact provenance and unchanged historical ActionCandidate serialization."""
from copy import deepcopy
from dataclasses import fields, replace
import json
from pathlib import Path
from uuid import uuid4
import pytest
from trex.archive import Archive, _reconstruct
from trex.archive_schema import archive_layout
from trex.candidate_hypotheses import candidate_hypothesis_ids, candidate_hypothesis_refs, hypothesis_ref, resolve_hypothesis_ref
from trex.identity import RecordRef, archive_uuid, digest
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable



def card(**changes):
    values = dict(hypothesis_id='hyp_0001_00', tick_created=1, description='Try a different native sampling temperature and compare strict yield per GPU-h.', evidence_refs=['evidence.route_ledger'], intent='evidence_acquisition', proposals=[{'method_family': 'rfd4_proteina', 'config_delta': {}}], comparison_refs=[], requested_observations=[])
    return HypothesisCard(**{**values, **changes})

def candidate(refs, **changes):
    values = dict(candidate_id='candidate_unchanged', hypothesis_refs=refs, parent_result_id=None, method_family='rfd4_proteina', config_delta={'num_samples': 8}, intent_contract={'execution_parent_ref': None, 'description': 'Preserve other fields'})
    return ActionCandidate(**{**values, **changes})

def ref(h=None, archive_id=None):
    return hypothesis_ref(h or card(), archive_id=archive_id or str(uuid4()))

def test_current_candidate_stores_seven_fields_with_one_exact_source_owner():
    refs = [ref()]
    row = candidate(refs)
    encoded = to_jsonable(row)
    assert len(fields(ActionCandidate)) == 7
    assert 'hypothesis_ids' not in {f.name for f in fields(ActionCandidate)}
    assert 'hypothesis_ids' not in encoded
    assert encoded['hypothesis_refs'] == [refs[0].to_dict()]
    assert [source.local_id for source in row.hypothesis_refs] == ['hyp_0001_00']
    assert candidate_hypothesis_ids(encoded) == [source.local_id for source in row.hypothesis_refs]
    assert candidate_hypothesis_refs(encoded) == refs
    rebuilt = _reconstruct(ActionCandidate, encoded)
    assert isinstance(rebuilt, ActionCandidate)
    assert rebuilt.hypothesis_refs == refs
    assert to_jsonable(rebuilt) == encoded

def test_empty_sources_and_multiple_revisions_are_preserved():
    assert to_jsonable(candidate([]))['hypothesis_refs'] == []
    aid = str(uuid4())
    refs = [ref(card(), aid), ref(card(description='Later revision'), aid), ref(card(hypothesis_id='hyp_0001_01'), aid)]
    row = candidate(refs)
    assert _reconstruct(ActionCandidate, to_jsonable(row)).hypothesis_refs == refs
    assert candidate_hypothesis_ids(row) == ['hyp_0001_00', 'hyp_0001_01']

@pytest.mark.parametrize('bad', [None, 'hyp_0001_00', ['hyp_0001_00'], [{}], [RecordRef(str(uuid4()), 'result', 'r1', '1' * 64)]])
def test_current_constructor_never_accepts_bare_or_wrong_kind_sources(bad):
    with pytest.raises(ValueError, match='hypothesis_refs'):
        candidate(bad)

@pytest.mark.parametrize('extra', [{'hypothesis_ids': ['hyp_0001_00']}])
def test_mixed_formats_are_rejected_without_losing_historical_fields(extra):
    raw = {**to_jsonable(candidate([ref()])), **extra}
    before = deepcopy(raw)
    with pytest.raises(ValueError, match='Unexpected|exact hypothesis_refs'):
        _reconstruct(ActionCandidate, raw)
    with pytest.raises(ValueError, match='Unexpected|exact hypothesis_refs'):
        candidate_hypothesis_refs(raw)
    assert raw == before

def test_nested_reference_parser_never_drops_unknown_reference_keys():
    raw = to_jsonable(candidate([ref()]))
    raw['hypothesis_refs'][0]['unexpected'] = 'must not disappear'
    with pytest.raises(ValueError, match='unexpected'):
        _reconstruct(ActionCandidate, raw)





def test_source_lookup_returns_exact_earlier_row_not_latest_and_owns_its_copy(tmp_path):
    archive = Archive(tmp_path / 'archive', target_id='target')
    aid = archive_uuid(archive.root, create=True)
    original = card()
    archive.append(original)
    frozen = ref(original, aid)
    archive.append(replace(original, description='Newer description', evidence_refs=['different evidence']))
    resolved = resolve_hypothesis_ref(archive, frozen)
    assert resolved == original
    resolved.evidence_refs.append('caller-owned mutation')
    assert resolve_hypothesis_ref(archive, frozen) == original
    assert resolve_hypothesis_ref(archive, frozen.to_dict()) == original

def test_source_lookup_rejects_wrong_archive_kind_hash_or_absent_id(tmp_path):
    archive = Archive(tmp_path / 'archive', target_id='target')
    aid = archive_uuid(archive.root, create=True)
    archive.append(card())
    frozen = ref(card(), aid)
    for bad in (replace(frozen, archive_id=str(uuid4())), replace(frozen, kind='result'), replace(frozen, local_id='missing'), replace(frozen, row_sha256='0' * 64)):
        with pytest.raises(ValueError):
            resolve_hypothesis_ref(archive, bad)

def test_layout_describes_new_sources_and_legacy_ids_without_an_extra_stream():
    layout = archive_layout()
    rows = [s for s in layout['streams'] if s['file_name'] == 'action_candidates.jsonl']
    assert len(rows) == 1
    row = rows[0]
    assert 'hypothesis_refs' in {f['name'] for f in row['fields']}
    assert 'hypothesis_ids' not in {f['name'] for f in row['fields']}
    assert 'legacy_fields' not in row



def test_archive_validator_handles_current_exact_candidate_sources(tmp_path):
    from trex.analysis import validate_archive
    archive=Archive(tmp_path/'archive',target_id='target')
    archive.append(candidate([ref()]))
    report=validate_archive(archive.root)
    assert report['ok'],report['errors']
    assert report['typed_record_counts']['action_candidates.jsonl']==1
    assert any('unknown hypothesis_id' in warning for warning in report['warnings'])

@pytest.mark.parametrize('bad', [{'hypothesis_refs': [{'kind': 'hypothesis'}]}, {'hypothesis_refs': None}, {'hypothesis_ids': ['historical']}])
def test_archive_validator_reports_invalid_sources_without_crashing(tmp_path, bad):
    from trex.analysis import validate_archive
    archive = Archive(tmp_path / 'archive', target_id='target')
    raw = {**to_jsonable(candidate([ref()])), **bad}
    (archive.root / 'action_candidates.jsonl').write_text(json.dumps(raw) + chr(10))
    report = validate_archive(archive.root)
    assert not report['ok']
    assert report['typed_record_counts']['action_candidates.jsonl'] == 0
    assert any(('typed schema validation failed' in error for error in report['errors']))
    assert any(('invalid hypothesis provenance' in error or 'exact hypothesis_refs' in error for error in report['errors']))
