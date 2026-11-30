"""Committed episode feedback retains exact old questions through the real projection.

Reuse the production approval/ledger/snapshot path with synthetic CPU inputs; no
provider/native/GPU execution is exercised.
"""
from copy import deepcopy
from dataclasses import replace

import pytest

from trex import campaign_contract
from trex.decision_context import prompt_view
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.schemas import HypothesisCard, to_jsonable
from trex.tests.fixtures.candidate_hypothesis_runtime import compiled
from trex.tests.fixtures.campaign_control import action, bridge, campaign, launch  # noqa: F401


@pytest.mark.parametrize("candidate_count", [1, 2])
def test_real_committed_projection_reads_all_source_revisions_once_and_keeps_old_question(
        campaign, monkeypatch, candidate_count):
    adapter, evidence, card, candidate = compiled(campaign)
    originals, candidates = [card], [candidate]
    if candidate_count == 2:
        other = replace(card, hypothesis_id="other-exact-question", description="Independent second question")
        adapter.archive.append(other)
        [other_candidate] = campaign_contract.build_candidates([other], evidence)
        originals.append(other)
        candidates.append(other_candidate)
    apply_actions(adapter, evidence.task_context,
        [action(evidence, item) for item in candidates], candidates,
        decision_id="exact-source-projection", selected_launches=[launch(item) for item in candidates])
    recorded = {item.candidate_id: deepcopy(adapter.ledger.read()["batches"][item.candidate_id]["approved_candidate"])
                for item in candidates}
    for row in recorded.values():
        assert not {"description", "intent", "comparison_refs", "requested_observations"}.intersection(
            row["intent_contract"])
    newer = replace(card, description="A later question must not overwrite the committed experiment",
        intent="evidence_acquisition", comparison_refs=[], requested_observations=[{
            "request_id": "later-only-request", "kind": "af2_refold", "protocol_id": "canonical_af2_target_aligned",
            "input_role": "generated_descendants"}])
    adapter.archive.append(newer)
    source_path = adapter.archive.root / "hypothesis_cards.jsonl"
    source_bytes = source_path.read_bytes()
    original_iter = adapter.archive.iter_records
    hypothesis_passes = []
    def observed_iter(cls, *args, **kwargs):
        if cls is HypothesisCard:
            hypothesis_passes.append(cls)
        return original_iter(cls, *args, **kwargs)
    monkeypatch.setattr(adapter.archive, "iter_records", observed_iter)
    for projection_number in (1, 2):
        context = runtime.project(adapter, evidence)
        # The existing projection pass also builds the exact-revision index;
        # episodes do not scan the archive again for each batch/candidate.
        assert len(hypothesis_passes) == projection_number
        episode, = [item for item in prompt_view(context)["decision_episode_memory"]["items"]
                    if item["decision_id"] == "exact-source-projection"]
        resolved, = runtime.resolve_context_refs(adapter, context, [episode["detail_ref"]])
        row = resolved["row"]
        assert set(row["source_decision"]["approved_candidate_ids"]) == set(recorded)
        for source, item in zip(originals, candidates):
            [question] = [q for q in row["questions"] if q["batch_id"] == item.candidate_id]
            assert question["description"] == source.description
            assert question["intent"] == source.intent
            assert question["description"] != newer.description
        assert not any(q.get("description") == newer.description for q in row["questions"])
    assert source_path.read_bytes() == source_bytes
    for cid, original in recorded.items():
        assert adapter.ledger.read()["batches"][cid]["approved_candidate"] == original
    assert to_jsonable(card)["description"] != to_jsonable(newer)["description"]
