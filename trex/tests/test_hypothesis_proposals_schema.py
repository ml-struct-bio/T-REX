"""Current execution alternatives and exact prior archive representations."""
from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import pytest
from trex.analysis import decision_trace, validate_archive
from trex.archive import Archive
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import AliasedHypothesisCard, HypothesisCard, PlannerOutput, hypothesis_action_families, hypothesis_parent_refs, hypothesis_proposals, hypothesis_description, to_jsonable
FIXTURES = Path(__file__).parent / 'fixtures'
OLD_PROPOSALS = {'recommended_action_families', 'config_delta_suggestions', 'execution_parent_ref', 'no_comparison_reason'}

def current():
    parent = {'archive_id': 'run', 'kind': 'result', 'local_id': 'parent', 'row_sha256': 'a' * 64}
    return HypothesisCard(hypothesis_id='current', tick_created=1, description='Compare declared method alternatives. Measured feedback motivates a wider sampling setting and a parent redesign.', evidence_refs=['evidence'], proposals=[{'method_family': 'rfd4_proteina', 'config_delta': {'backbone_tsr_k': 8}}, {'method_family': 'rfd4_proteina', 'config_delta': {'backbone_tsr_k': 32}}, {'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 8}, 'execution_parent_ref': parent}])

def test_current8_fields_keep_method_setting_and_parent_choices_together():
    card = current()
    raw = to_jsonable(card)
    assert len(fields(HypothesisCard)) == 8
    assert not OLD_PROPOSALS & raw.keys()
    assert True and isinstance(card, HypothesisCard)
    assert hypothesis_description(card) == card.description
    assert hypothesis_description(card) == card.description
    assert hypothesis_action_families(card) == ['rfd4_proteina', 'rfd4_proteina', 'proteinmpnn_redesign']
    assert hypothesis_parent_refs(card) == [card.proposals[2]['execution_parent_ref']]
    assert hypothesis_proposals(card) == card.proposals
    assert _reconstruct(HypothesisCard, raw) == card

@pytest.mark.parametrize('extra', [{'recommended_action_families': []}, {'config_delta_suggestions': {}}, {'execution_parent_ref': None}, {'no_comparison_reason': 'old explanation'}, {'reasoning_trace': {}}, {'target_id': 'target', 'card_profile': 'hypothesis_cards'}])
def test_new_and_historical_representations_are_not_silently_mixed(extra):
    with pytest.raises(ValueError):
        _reconstruct(HypothesisCard, {**to_jsonable(current()), **extra})

def test_current_alias_empty_origin_and_proposals_round_trip_direct_and_nested(tmp_path):
    raw = {**to_jsonable(current()), 'reference_origin': {}}
    card = _reconstruct(HypothesisCard, raw)
    assert type(card) is AliasedHypothesisCard and len(fields(AliasedHypothesisCard)) == 9
    assert to_jsonable(card) == raw
    output = PlannerOutput(valid=True, abstain=False,  fail_reason=None, cards=[card], rationale='Batch explanation', raw_text='{}', usage={})
    assert to_jsonable(output)['cards'] == [raw]
    archive = Archive(tmp_path / 'archive', target_id='target')
    archive.append(card)
    assert list(archive.iter_records(HypothesisCard)) == [card]
