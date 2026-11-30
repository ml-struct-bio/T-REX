"""Fixtures and helpers that ``test_dispatch_attempt_writers.py`` shares with other test modules."""

from trex.tests.fixtures.archive_views import append_all
from dataclasses import replace
import json
from trex.archive import Archive
from trex.campaign.runtime import WorkerSlot
from trex.schemas import DispatchRecord
from trex.schemas import DispatchRecord
from trex.tests.fixtures.launch_exact_attribution import _case


def _parse_fixture(tmp_path, *, kind='exact', attempt=3, archive_start=True):
    (candidate, launches, started, _) = _case(kind)
    archive = Archive(tmp_path / 'archive')
    output = archive.root / 'worker_outputs' / 'fixture'
    output.mkdir(parents=True)
    (output / 'launch.json').write_text(json.dumps({'candidate_id': candidate.candidate_id, 'family': candidate.method_family, 'method_definition': {'family': candidate.method_family, 'runtime_bucket_id': 'fixture'}}))
    started = replace(started, attempt=attempt, worker_started_at=100.0, worker_slot='0', gpu_id='1', output_dir=str(output))
    archive.append(candidate)
    append_all(archive, launches)
    if archive_start:
        archive.append(started)
    slot = WorkerSlot(slot_id=0, gpu_id='1', cand=candidate, out_dir=output, launched_at=100.0, tick_id=started.tick_id, dispatch_record=started)
    return (archive, slot, started)


def _parse_failures(archive):
    return [row for row in archive.iter_records(DispatchRecord) if row.status == 'parse_failed']
