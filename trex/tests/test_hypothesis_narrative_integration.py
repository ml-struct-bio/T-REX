"""A golden narrative replay and adaptive same-domain proposals keep their information."""

from trex.tests.fixtures.campaign_control import bridge
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_revision_index
from dataclasses import replace
import json
from pathlib import Path
from trex.tests.fixtures.candidate_hypothesis_runtime import assert_source_description_visible
from trex import campaign_contract, planner
from trex.archive import Archive
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import HypothesisCard, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, card

def test_exact_current_prose_survives_reconstruction_and_archive(tmp_path):
    description = (
        'Compare a new native sampling setting with the measured parent.\n'
        'The previous generation produced few distinct strict designs. '
        'Sampling diversity may be limiting the route. '
        'Compare a declared alternative setting under the shared budget.\n'
        'Does the alternative setting improve the observed yield? '
        'Choose whether to allocate the next tranche to this route.\n'
        'Additional strict designs at useful cost support the proposal; '
        'no useful yield is unfavorable; an incomplete comparison is inconclusive.'
    )
    rows = [to_jsonable(HypothesisCard('current-narrative', 1, description, ['evidence'],
        proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {}}]))]
    archive = Archive(tmp_path / 'archive', target_id='target')
    for raw in rows:
        restored = _reconstruct(HypothesisCard, raw)
        assert type(restored) is HypothesisCard
        assert to_jsonable(restored) == raw
        archive.append(restored)
    assert [to_jsonable(row) for row in archive.iter_records(HypothesisCard)] == rows
    assert [digest(to_jsonable(row)) for row in archive.iter_records(HypothesisCard)] == [digest(row) for row in rows]

def test_feedback_can_motivate_a_different_declared_configuration(campaign):
    (adapter, evidence) = campaign
    initial = card(evidence)
    initial['description'] = 'A small sequence-redesign comparison may retain the measured parent pose. The parent is available; measure the declared route before allocating another tranche.'
    initial['proposals'][0]['config_delta']['num_sequences'] = 2
    first = planner._materialize_cards({'cards': [initial]}, target_id=evidence.target_id, tick_id=1)[0]
    candidate1 = campaign_contract.build_candidates([first], evidence)[0]
    adapter.archive.append(first)
    feedback = 'The previous route produced little useful diversity; reconsider effort and use a different declared setting.'
    revised = card(evidence)
    revised.update(description='A wider sequence sample may improve useful diversity.\n' + feedback)
    revised['proposals'][0]['config_delta']['num_sequences'] = 7
    obj = {'abstain': False, 'confidence': 0.5, 'cards': [revised], 'rationale': 'Revise the strategy using available evidence'}
    assert planner._validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    second = planner._materialize_cards(obj, target_id=evidence.target_id, tick_id=2)[0]
    candidate2 = campaign_contract.build_candidates([second], evidence)[0]
    assert candidate1.config_delta['num_sequences'] == 2
    assert candidate2.config_delta['num_sequences'] == 7
    assert revised['description'] == second.description and feedback in second.description
    assert_source_description_visible(evidence, second, candidate2)
    assert 'description' not in candidate2.intent_contract
    assert candidate_intent_contracts(candidate2, hypothesis_revision_index([first, second]), archive_id=adapter.origin)[0]['description'] == second.description
    assert not {'reasoning_trace', 'decision_question', 'expected_information', 'outcomes'} & to_jsonable(second).keys()

def test_decision_trace_keeps_current_and_prior_descriptions(tmp_path):
    from trex.analysis import decision_trace
    current = {'hypothesis_id': 'new', 'tick_created': 1, 'description': 'Compare a declared alternative.\n' + 'Measured feedback motivates a different strategy. ' * 30}
    prior = {'hypothesis_id': 'old', 'tick_created': 2, 'description': 'Recorded historical question.\nold signal\nold interpretation\nold next step'}
    (tmp_path / 'evidence_summaries.jsonl').write_text(json.dumps({'tick_id': 'tick001'}) + '\n' + json.dumps({'tick_id': 'tick002'}) + '\n')
    (tmp_path / 'hypothesis_cards.jsonl').write_text(json.dumps(current) + '\n' + json.dumps(prior) + '\n')
    rows = decision_trace(tmp_path)
    assert rows[0]['hypotheses'][0]['description'] == current['description']
    assert 'reasoning_trace' not in rows[0]['hypotheses'][0]
    assert rows[1]['hypotheses'][0]['description'] == prior['description']
    assert 'reasoning_trace' not in rows[1]['hypotheses'][0]

def test_compact_planner_appendix_uses_the_same_current_card_contract(campaign):
    prompt = planner.planner_system_prompt(compact_output=True)
    appendix = prompt.split('Output profile explicit_explanation:', 1)[1]
    assert 'description' in appendix
    assert all((name not in appendix for name in ('reasoning_trace', 'decision_question', 'expected_information', 'outcomes')))
