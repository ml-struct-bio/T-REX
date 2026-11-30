"""Role reuse is actual fact delivery, not hidden cache authority."""
import copy
import json
from functools import partial
from unittest.mock import MagicMock

import pytest

from trex import planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.identity import ContextIntegrityError, digest
from trex.tests.fixtures.lookup_dialogue import campaign, bridge, request, reply, final_card


def test_planner_lookup_is_in_supervisor_actual_input_without_second_lookup(campaign, monkeypatch):
    adapter, evidence = campaign
    shared = {}
    resolver = partial(runtime.resolve_context_refs, adapter, evidence.task_context)
    planned = MagicMock()
    planned.chat.side_effect = [reply(request(evidence)), reply(final_card(evidence))]
    monkeypatch.setattr(planner, 'create_client', lambda *a, **k: planned)
    result = planner.call_planner(evidence, [], [], tick_id_int=1,
                                  context_resolver=resolver, shared_context=shared)
    assert result.valid, result.fail_reason
    assert planned.chat.call_count == 2
    facts = copy.deepcopy(shared)
    reviewed = MagicMock()
    reviewed.chat.return_value = reply({'abstain': True, 'confidence': .7,
        'candidate_decisions': [], 'actions': [], 'rationale': 'Wait for comparison'})
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: reviewed)
    output = supervisor.call_supervisor(evidence, [], [], context_resolver=resolver, shared_context=shared)
    assert output.valid and reviewed.chat.call_count == 1
    actual = json.loads(reviewed.chat.call_args.args[0][0]['content'])
    shown = actual['context_expansions'][0]
    assert shown['ref'] == request(evidence)['needs_context_refs'][0]
    assert digest(shown['row']) == shown['ref']['row_sha256']
    assert {k: v for k, v in shared.items() if k != "role_cycles"} == {k: v for k, v in facts.items() if k != "role_cycles"}
    assert shared["role_cycles"]["planner"] == facts["role_cycles"]["planner"]
    assert "supervisor" in shared["role_cycles"]
    # Mutation of a returned display does not change the shared facts.
    shown['row']['display_only'] = True
    assert {k: v for k, v in shared.items() if k != "role_cycles"} == {k: v for k, v in facts.items() if k != "role_cycles"}


def test_shared_facts_cannot_cross_snapshot(campaign):
    from trex.llm.lookup_dialogue import _shared_facts
    _, evidence = campaign
    context = evidence.task_context
    shared = {}
    _shared_facts(shared, context, {})
    with pytest.raises(ContextIntegrityError, match='another context'):
        _shared_facts(shared, {**context, 'snapshot_id': digest('later')}, {})


def test_cached_snapshot_invalidates_on_source_change_and_keeps_private_rows(campaign):
    adapter, evidence = campaign
    context = evidence.task_context
    first = runtime.load_snapshot(adapter, context['snapshot_id'])
    assert runtime.load_snapshot(adapter, context['snapshot_id']) is first
    ref = request(evidence)['needs_context_refs'][0]
    resolved = runtime.resolve_context_refs(adapter, context, [ref])[0]
    resolved['row']['display_only'] = True
    assert 'display_only' not in runtime.resolve_context_refs(adapter, context, [ref])[0]['row']
    path = adapter.archive.root / 'evidence_snapshots' / (context['snapshot_id'] + '.json')
    data = json.loads(path.read_text())
    data['entries'][0]['row']['corrupt'] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ContextIntegrityError):
        runtime.load_snapshot(adapter, context['snapshot_id'])
