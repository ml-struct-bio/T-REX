"""Independent label history/view compatibility without changing scientific bindings.

CPU boundary fixtures only; no native/provider/GPU qualification is claimed.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from trex import supervisor
from trex.archive import Archive, _reconstruct
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_ref, hypothesis_revision_index
from trex.decision_context import compact_row
from trex.identity import digest
from trex.llm.context_packing import _core_candidates
from trex.schemas import ActionCandidate, to_jsonable
from trex.tests.fixtures.candidate_hypothesis_runtime import compiled
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401


REMOVED_LABELS = {"parent_selection_source", "frozen_parent_basis"}


def render(candidate, evidence, cards, form):
    index = hypothesis_revision_index(cards)
    value = supervisor._candidate_for_prompt(candidate, evidence=evidence, source_index=index)
    payload = {"candidates": [value]}
    if form == "core":
        _core_candidates(payload)
    return payload["candidates"][0]["intent_contract"]



    # This proves raw compatibility, not validity or authorization of old metadata.





@pytest.mark.parametrize("form", ["full", "core"])
def test_new_candidate_views_do_not_invent_missing_labels(campaign, form):
    adapter, evidence, card, candidate = compiled(campaign)
    before = deepcopy(to_jsonable(candidate))
    assert not REMOVED_LABELS.intersection(candidate.intent_contract)
    [source_view] = candidate_intent_contracts(candidate, hypothesis_revision_index([card]), archive_id=adapter.origin)
    assert not REMOVED_LABELS.intersection(source_view)
    shown = render(candidate, evidence, [card], form)
    assert isinstance(shown, dict) and not REMOVED_LABELS.intersection(shown)
    assert shown["execution_parent_ref"] == candidate.intent_contract["execution_parent_ref"]
    assert shown["frozen_parent"]["sha256"] == candidate.intent_contract["frozen_parent"]["sha256"]
    assert to_jsonable(candidate) == before





@pytest.mark.parametrize("form", ["full", "core"])
def test_plural_exact_source_views_remain_label_free_without_selecting_a_first_source(campaign, form):
    adapter, evidence, card, candidate = compiled(campaign)
    second = replace(card, description="Second exact question about the same input", intent="evidence_acquisition",
        requested_observations=[{"request_id": "second", "kind": "af2_refold", "protocol_id": "canonical_af2_target_aligned",
                                 "input_role": "generated_descendants"}])
    candidate = replace(candidate, hypothesis_refs=[hypothesis_ref(second, archive_id=adapter.origin),
                                                   hypothesis_ref(card, archive_id=adapter.origin)])
    before = deepcopy(to_jsonable(candidate))
    shown = render(candidate, evidence, [card, second], form)
    assert isinstance(shown, list) and len(shown) == 2
    assert [item["intent"] for item in shown] == [second.intent, card.intent]
    assert all(not REMOVED_LABELS.intersection(item) for item in shown)
    assert to_jsonable(candidate) == before





def test_input_row_derived_basis_stays_available_after_candidate_copy_removal(campaign):
    _, evidence, _, candidate = compiled(campaign)
    assert "frozen_parent_basis" not in candidate.intent_contract
    row = next(item for item in evidence.task_context["input_rows"]
               if item["ref"] == candidate.intent_contract["execution_parent_ref"])
    before = deepcopy(row)
    assert row["frozen_parent_basis"] == "native_design_input"
    shown = compact_row(row, "registered_admissible_parent")
    assert shown["frozen_parent_basis"] == row["frozen_parent_basis"]
    assert shown["frozen_parent"]["sha256"] == candidate.intent_contract["frozen_parent"]["sha256"]
    assert shown["frozen_metric_reference"]["sha256"] == candidate.intent_contract["frozen_metric_reference"]["sha256"]
    assert row == before


def test_optional_proton_payload_and_comparator_metadata_are_not_rewritten_by_label_reading(campaign):
    adapter, evidence, card, candidate = compiled(campaign)
    proton = {"parent_ref": deepcopy(candidate.intent_contract["execution_parent_ref"]),
              "request": {"cpu_threads": 4, "native": {"lambda": .3, "seed": 0}}}
    candidate = replace(candidate, intent_contract={**deepcopy(candidate.intent_contract),
        "proton_execution": proton, "primary_comparison_source": "recorded_group4_comparator_metadata"})
    before = deepcopy(to_jsonable(candidate))
    [view] = candidate_intent_contracts(candidate, hypothesis_revision_index([card]), archive_id=adapter.origin)
    assert view["proton_execution"] == proton
    assert view["primary_comparison_source"] == candidate.intent_contract["primary_comparison_source"]
    assert not REMOVED_LABELS.intersection(view)
    render(candidate, evidence, [card], "full")
    render(candidate, evidence, [card], "core")
    assert to_jsonable(candidate) == before and digest(to_jsonable(candidate)) == digest(before)



