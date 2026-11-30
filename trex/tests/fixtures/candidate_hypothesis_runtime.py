"""Fixtures and helpers that ``test_candidate_hypothesis_runtime.py`` shares with other test modules."""

import json
from trex import campaign_contract
from trex.candidate_hypotheses import hypothesis_ref
from trex.schemas import HypothesisCard
from trex.supervisor import build_user_prompt
from trex.tests.fixtures.campaign_control import campaign


DESCRIPTION = 'Redesign the measured parent while preserving the canonical evaluation protocol. Use the outcome to decide whether further sequence exploration is useful. ' * 6


def assert_source_description_visible(evidence, card, candidate):
    """Verify the actual role boundary keeps the exact source without a candidate copy."""
    payload = json.loads(build_user_prompt(evidence, [card], [candidate]))
    ref = hypothesis_ref(card, archive_id=evidence.task_context['archive_id']).to_dict()
    assert payload['candidates'][0]['hypothesis_refs'] == [ref]
    source = next((row for row in payload['hypotheses'] if row.get('ref') == ref))
    assert source['description'] == card.description
    assert source['evidence_refs'] == card.evidence_refs
    assert 'evidence_refs' not in payload['candidates'][0]
    assert not hasattr(candidate, 'evidence_refs')
    assert 'expected_signal' not in payload['candidates'][0]
    assert not hasattr(candidate, 'expected_signal')


def compiled(campaign):
    (adapter, evidence) = campaign
    card = HypothesisCard(hypothesis_id='exact-source-question', tick_created=2, description=DESCRIPTION, evidence_refs=['evidence'], intent='structural_improvement', comparison_refs=[{'ref': evidence.task_context['input_rows'][0]['ref']}], proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}}])
    adapter.archive.append(card)
    candidate = campaign_contract.build_candidates([card], evidence)[0]
    return (adapter, evidence, card, candidate)
