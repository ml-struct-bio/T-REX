"""Current hypothesis narrative and exact historical archive representations."""
from trex.tests.fixtures.archive_views import active_hypotheses
from dataclasses import fields
import json
from pathlib import Path
import pytest
from trex.analysis import validate_archive
from trex.archive import Archive
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import AliasedHypothesisCard, HypothesisCard, PlannerOutput, hypothesis_description, to_jsonable
OLD_PROSE = {'claim', 'rationale', 'reasoning_trace', 'decision_question', 'expected_information', 'outcomes'}
META = {'target_id', 'card_profile', 'reference_origin'}
FIXTURE = Path(__file__).parent / 'fixtures/hypothesis_metadata_v1.json'

def current(**kwargs):
    return HypothesisCard(hypothesis_id='h', tick_created=1, description='Does this same binder retain its interface across states?\nCompare the same sequence; use the observations to choose the next parent.', evidence_refs=['evidence'], proposals=[], **kwargs)

def test_current_has8_fields_and_one_narrative():
    row = current()
    assert len(fields(HypothesisCard)) == 8
    assert not (OLD_PROSE | META) & set(to_jsonable(row))
    assert isinstance(row, HypothesisCard)
    assert hypothesis_description(row) == row.description

def test_current_alias_preserves_new_description_and_origin(tmp_path):
    origin = {'reference_view_id': 'view', 'bindings': {'R1': {'archive_id': 'old', 'kind': 'result', 'local_id': 'parent'}}}
    raw = {**to_jsonable(current()), 'reference_origin': origin}
    restored = _reconstruct(HypothesisCard, raw)
    assert type(restored) is AliasedHypothesisCard
    assert isinstance(restored, HypothesisCard)
    assert to_jsonable(restored) == raw
    archive = Archive(tmp_path / 'archive', target_id='target')
    archive.append(restored)
    assert list(archive.iter_records(HypothesisCard)) == [restored]
    assert active_hypotheses(archive, target_id='target') == [restored]
    assert not active_hypotheses(archive, target_id='other')

@pytest.mark.parametrize('extra', [{'decision_question': 'old question'}, {'reasoning_trace': {}}, {'expected_information': 'old expectation'}, {'outcomes': {}}, {'target_id': 'target', 'card_profile': 'hypothesis_cards'}])
def test_ambiguous_current_and_old_representations_are_rejected(extra):
    with pytest.raises(ValueError):
        _reconstruct(HypothesisCard, {**to_jsonable(current()), **extra})

def test_empty_current_alias_origin_round_trips_direct_and_nested():
    raw = {**to_jsonable(current()), 'reference_origin': {}}
    restored = _reconstruct(HypothesisCard, raw)
    assert type(restored) is AliasedHypothesisCard
    assert to_jsonable(restored) == raw
    assert digest(to_jsonable(restored)) == digest(raw)
    output = PlannerOutput(valid=True, abstain=False,  fail_reason=None, cards=[restored], rationale='Batch explanation', raw_text='{}', usage={})
    assert to_jsonable(output)['cards'] == [raw]
