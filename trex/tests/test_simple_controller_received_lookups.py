"""A lookup whose complete result the input already carries is not resolved again.

One identity per lookup kind (full row, page, scope, structure summary) is used both to
refuse a repeated request and to recognise results received from the other role. The
Planner->Supervisor case checks that shared pages and structure summaries are not fetched
and inserted twice.
"""
import copy
import json
from functools import partial
from unittest.mock import MagicMock

import pytest

from trex import planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.llm import lookup_dialogue as dialogue
from trex.tests.fixtures.lookup_dialogue import final_card, reply, request
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401
from trex.tests.fixtures.evidence_pages import page_request


@pytest.mark.parametrize("kind", ["full", "page", "structure"])
def test_shared_lookup_is_not_resolved_or_inserted_twice(campaign, monkeypatch, kind):
    adapter, evidence = campaign
    monkeypatch.setattr(dialogue, "_recovering", lambda: True)
    if kind == "full":
        ask, key = request(evidence), "context_expansions"
    elif kind == "page":
        ask, key = page_request(evidence), "context_pages"
    else:
        import trex.structure_summary as summary
        monkeypatch.setattr(summary, "summarize", lambda row: {"profile": summary.PROFILE, "pae": {"median": 9.5}})
        ask = {"snapshot_id": evidence.task_context["snapshot_id"],
               "needs_structure_summaries": [evidence.task_context["input_rows"][0]["ref"]],
               "rationale": "Read the canonical result diagnostics"}
        key = "context_structure_summaries"
    resolver = MagicMock(wraps=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    shared, planned, reviewed = {}, MagicMock(), MagicMock()
    planned.chat.side_effect = [reply(ask), reply(final_card(evidence))]
    monkeypatch.setattr(planner, "create_client", lambda *a, **k: planned)
    proposal = planner.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolver, shared_context=shared)
    assert proposal.valid, proposal.fail_reason
    reviewed.chat.side_effect = [reply(ask), reply({"abstain": True, "candidate_decisions": [], "actions": [],
                                                    "rationale": "Use the evidence already supplied."})]
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **k: reviewed)
    out = supervisor.call_supervisor(evidence, [], [], context_resolver=resolver, shared_context=shared)
    assert out.valid, out.fail_reason
    first = json.loads(reviewed.chat.call_args_list[0].args[0][0]["content"])
    second = json.loads(reviewed.chat.call_args_list[1].args[0][0]["content"])
    assert len(first[key]) == 1, "the Planner's result reaches the Supervisor's first input"
    assert len(second[key]) == 1 and resolver.call_count == 1, "the repeat is refused, not re-resolved"
    refusal = out.usage["context_lookup_refusals"][0]
    assert refusal["reason_code"] == "repeated_request"
    assert f"refs[0] is already in this input at {key}[0]" in refusal["reason"], "the model is told where it is"


def test_received_identities_cover_complete_results_only(campaign):
    _, evidence = campaign
    context = evidence.task_context
    row_ref = copy.deepcopy(context["input_rows"][0]["ref"])
    scope = {"collection": "parents", "where": {"local_id": row_ref["local_id"]}, "offset": 0, "limit": 4}
    page = page_request(evidence)["needs_context_pages"][0]
    body = {"context_scope_results": [{"request": scope, "rows": []}],
            "context_pages": [{"request": page, "data": {}}],
            "context_expansions": [{"ref": row_ref, "row": {"partial": "facts"}}]}  # hash does not match
    received = dialogue._received_lookups(body)
    assert dialogue._lookup_identity("needs_context_scopes", scope) in received
    assert dialogue._lookup_identity("needs_context_pages", page) in received
    assert dialogue._lookup_identity("needs_context_refs", row_ref) not in received, "partial facts allow the full row"
    other_page = {**page, "offset": 16}
    assert dialogue._lookup_identity("needs_context_pages", other_page) not in received, "another page is another request"
    assert received[dialogue._lookup_identity("needs_context_pages", page)] == "context_pages[0]"
    assert dialogue._received_lookups({"context_pages": [{"request": "malformed"}]}) == {}
