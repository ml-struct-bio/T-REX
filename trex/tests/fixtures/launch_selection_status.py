"""Fixtures and helpers that ``test_launch_selection_status.py`` shares with other test modules."""

from trex.schemas import LaunchDecision
from trex.archive import Archive
from trex.schemas import ActionCandidate, LaunchDecision


def _mixed_archive(path):
    archive = Archive(path)
    rows = []
    for (cid, status) in [('current', 'selected'), ('second', 'selected'), ('denied', 'rejected')]:
        archive.append(ActionCandidate(cid, [], None, 'rfd4_proteina', {}))
        if cid == 'second':
            row = LaunchDecision(launch_id='L-' + cid, tick_id='selection-round', candidate_id=cid, status=status, mode=None, system_reason='Selection provenance')
        else:
            row = LaunchDecision('L-' + cid, 'selection-round', cid, status, 'explore', 'Selection provenance')
        archive.append(row)
        rows.append(row)
    return (archive, rows)
