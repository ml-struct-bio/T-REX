"""Flat launch modes preserve old row shapes, exact hashes and mixed archives."""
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
from trex.schemas import LaunchDecision, launch_mode, to_jsonable

@pytest.mark.parametrize('mode', [None, 'explore', 'required_assessment', ''])
def test_new_launch_record_stores_mode_directly_without_a_metadata_container(mode):
    launch = LaunchDecision('new-launch', 'selected-tick', 'candidate', 'selected', mode, 'Original reason')
    row = to_jsonable(launch)
    assert [field.name for field in fields(LaunchDecision)] == ['launch_id', 'tick_id', 'candidate_id', 'status', 'mode', 'system_reason']
    assert row['mode'] == mode and 'resource_class_concrete' not in row
    assert not hasattr(launch, 'resource_class_concrete')
    assert launch_mode(launch) == launch_mode(row) == mode
    assert _reconstruct(LaunchDecision, row) == launch

@pytest.mark.parametrize('invalid', [{}, {'mode': 'explore'}, [], True, 0, 1.5])
def test_old_positional_metadata_cannot_silently_become_a_current_mode(invalid):
    with pytest.raises(ValueError, match='string or None'):
        LaunchDecision('new-launch', 'selected-tick', 'candidate', 'selected', invalid, 'Original reason')

def test_missing_current_mode_is_not_invented_from_status_or_candidate():
    row = to_jsonable(LaunchDecision('new-launch', 'tick', 'explore-candidate', 'selected', None, 'No classified mode'))
    assert launch_mode(row) is None
    row.pop('mode')
    with pytest.raises(TypeError, match="missing.*mode"):
        _reconstruct(LaunchDecision, row)
    assert launch_mode(None) is None

@dataclass(frozen=True)
class _ApprovedLaunch:
    approved_launch: LaunchDecision
