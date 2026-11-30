"""System reasons remain distinct from exact historical generic launch reasons."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, fields
import hashlib
import json
import pytest
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.identity import EvidenceSnapshot, RecordRef, digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import LaunchDecision, launch_recorded_reason, to_jsonable

@pytest.mark.parametrize('reason', [None, 'Reserved mandatory evaluation', ''])
def test_new_launch_stores_only_its_explicit_nullable_system_reason(reason):
    launch = LaunchDecision('new-launch', 'tick', 'candidate', 'selected', None, reason)
    row = to_jsonable(launch)
    assert [field.name for field in fields(LaunchDecision)] == ['launch_id', 'tick_id', 'candidate_id', 'status', 'mode', 'system_reason']
    assert row['system_reason'] == reason and row['mode'] is None
    assert 'why' not in row and 'resource_class_concrete' not in row
    assert not hasattr(launch, 'why')
    assert launch_recorded_reason(launch) == launch_recorded_reason(row) == reason
    assert _reconstruct(LaunchDecision, row) == launch

@pytest.mark.parametrize('invalid', [{}, [], False, 0, 1.5])
def test_new_system_reason_shape_rejects_nontext_without_constraining_legacy_values(invalid):
    with pytest.raises(ValueError, match='system_reason must be a string or None'):
        LaunchDecision('new-launch', 'tick', 'candidate', 'selected', None, invalid)

@dataclass(frozen=True)
class _ApprovedLaunch:
    approved_launch: LaunchDecision

@pytest.mark.parametrize('missing', ['mode', 'system_reason'])
def test_required_current_fields_are_not_invented_from_selection_labels(missing):
    row = to_jsonable(LaunchDecision('new-launch', 'tick', 'candidate', 'selected', None, None))
    row.pop(missing)
    with pytest.raises(TypeError):
        _reconstruct(LaunchDecision, row)
    assert launch_recorded_reason(None) is None

@pytest.mark.parametrize('damage', ['missing_id', 'wrong_id_type', 'unknown_field'])
def test_archive_validation_reports_real_errors_in_current_launch(tmp_path, damage):
    from trex.analysis import validate_archive
    archive = Archive(tmp_path / 'archive')
    row = to_jsonable(LaunchDecision('new-launch', 'tick', 'candidate', 'selected', None, None))
    if damage == 'missing_id':
        row.pop('launch_id')
        expected = "missing required fields: ['launch_id']"
    elif damage == 'wrong_id_type':
        row['launch_id'] = True
        expected = 'launch_id'
    else:
        row['unrecognized_launch_flag'] = True
        expected = "unknown fields: ['unrecognized_launch_flag']"
    path = archive.root / 'launch_decisions.jsonl'
    raw = (json.dumps(row) + '\n').encode()
    path.write_bytes(raw)
    before = hashlib.sha256(raw).hexdigest()
    report = validate_archive(archive.root)
    assert not report['ok']
    assert any(('launch_decisions.jsonl:record 1:' in error and expected in error for error in report['errors']))
    assert path.read_bytes() == raw and hashlib.sha256(path.read_bytes()).hexdigest() == before
