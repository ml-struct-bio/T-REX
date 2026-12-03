"""Role reuse is actual fact delivery, not hidden cache authority."""
import copy
import json
from functools import partial
from unittest.mock import MagicMock

import pytest

from trex import planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.identity import ContextIntegrityError, digest
from trex.tests.fixtures.role_dialogue import campaign, bridge, request, reply, final_card


def test_cached_snapshot_invalidates_on_source_change_and_keeps_private_rows(campaign):
    adapter, evidence = campaign
    context = evidence.task_context
    first = runtime.load_snapshot(adapter, context['snapshot_id'])
    assert runtime.load_snapshot(adapter, context['snapshot_id']) is first
    ref = runtime.RecordRef(**context['input_rows'][0]['ref'])
    resolved = first.resolve(ref)
    resolved['display_only'] = True
    assert 'display_only' not in runtime.load_snapshot(adapter, context['snapshot_id']).resolve(ref)
    path = adapter.archive.root / 'evidence_snapshots' / (context['snapshot_id'] + '.json')
    data = json.loads(path.read_text())
    data['entries'][0]['row']['corrupt'] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ContextIntegrityError):
        runtime.load_snapshot(adapter, context['snapshot_id'])
