"""Fixtures and helpers that ``test_launch_validation_integrity.py`` shares with other test modules."""

from copy import deepcopy
import json
from trex.analysis import validate_archive
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, to_jsonable


def _launch(shape='current', status='selected'):
    assert shape == 'current'
    return to_jsonable(LaunchDecision('L1', 'T1', 'C1', status, 'explore', None))


def _dispatch(candidate='C1', status='started', launch_id='L1'):
    return to_jsonable(DispatchRecord('D1', 'T2', candidate, status, launch_id=launch_id))


def _validate(tmp_path, launches, dispatches=()):
    """Use real raw-file validation, including schema reconstruction; preserve bytes."""
    tmp_path.mkdir(exist_ok=True)
    rows = {'action_candidates.jsonl': [to_jsonable(ActionCandidate(cid, [], None, 'rfd4_proteina', {})) for cid in ('C1', 'C2')], 'launch_decisions.jsonl': launches, 'dispatch_records.jsonl': dispatches}
    original = deepcopy(rows)
    for (name, values) in rows.items():
        (tmp_path / name).write_text(''.join((json.dumps(value) + '\n' for value in values)))
    before = {name: (tmp_path / name).read_bytes() for name in rows}
    result = validate_archive(tmp_path)
    assert {name: (tmp_path / name).read_bytes() for name in rows} == before
    assert rows == original
    return result
