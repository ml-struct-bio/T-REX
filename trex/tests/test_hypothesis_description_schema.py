"""Eight-field hypotheses preserve exact prose, reference identity and history."""
from dataclasses import fields
from copy import deepcopy
import json
from pathlib import Path
import pytest
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.identity import RecordRef, digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import HypothesisCard, AliasedHypothesisCard, PlannerOutput, hypothesis_comparison_refs, hypothesis_description, to_jsonable
FIELDS = {'hypothesis_id', 'tick_created', 'description', 'evidence_refs', 'intent', 'proposals', 'comparison_refs', 'requested_observations'}
FIXTURES = Path(__file__).parent / 'fixtures'

def ref(local_id='original'):
    return {'archive_id': '11111111-1111-4111-8111-111111111111', 'kind': 'result', 'local_id': local_id, 'row_sha256': 'a' * 64}

def fresh(**changes):
    values = dict(hypothesis_id='new', tick_created=7, description='Does the changed route buy additional distinct strict designs?\n\nThe recorded costs and duplicate outcomes motivate another native setting. Keep uncertainty explicit and revise the next choice using observed feedback. ' * 4, evidence_refs=['evidence.route_ledger'], proposals=[{'method_family': 'rfd4_proteina', 'config_delta': {'backbone_tsr_k': 8}}], comparison_refs=[{'ref': ref(), 'primary': True}, {'ref': ref('other')}])
    values.update(changes)
    return HypothesisCard(**values)

def test_one_complete_description_has_no_derived_or_stored_old_prose_fields():
    card = fresh()
    assert {f.name for f in fields(HypothesisCard)} == FIELDS
    assert set(to_jsonable(card)) == FIELDS
    for name in ('claim', 'rationale', 'primary_comparison_ref', 'status', 'ttl_ticks'):
        assert not hasattr(card, name)
    assert True and True
    for read in (hypothesis_description, hypothesis_description, hypothesis_description):
        assert read(card) == card.description
        assert read(to_jsonable(card)) == card.description
    raw = to_jsonable(card)
    assert to_jsonable(_reconstruct(HypothesisCard, raw)) == raw
    assert digest(to_jsonable(_reconstruct(HypothesisCard, raw))) == digest(raw)

def test_comparison_role_metadata_never_changes_record_identity_or_list_order():
    card = fresh()
    before = deepcopy(to_jsonable(card))
    refs = hypothesis_comparison_refs(card)
    assert refs == [ref(), ref('other')]
    assert hypothesis_comparison_refs(before) == refs
    assert RecordRef.from_json(refs[0]).to_dict() == ref()
    assert digest(refs[0]) == digest(ref())
    assert all(('primary' not in item for item in refs))
    assert to_jsonable(card) == before
    assert card.comparison_refs[0]['primary'] is True

@pytest.mark.parametrize('value', [None, 'not-a-list', [{'archive_id': 'old', 'kind': 'result'}], [7], [{'ref': 'R1'}], [{'ref': ref(), 'primary': 1}], [{'ref': ref(), 'rank': 1}]])
def test_ambiguous_new_comparison_representation_is_never_repaired_or_dropped(value):
    raw = {**to_jsonable(fresh()), 'comparison_refs': value}
    before = deepcopy(raw)
    with pytest.raises(ValueError, match='comparison_refs'):
        hypothesis_comparison_refs(raw)
    with pytest.raises(ValueError, match='comparison_refs'):
        _reconstruct(HypothesisCard, raw)
    assert raw == before

@pytest.mark.parametrize('extra', [{'claim': 'old claim'}, {'rationale': 'old rationale'}, {'primary_comparison_ref': ref()}, {'mode_affinity': None}, {'status': 'active'}, {'expected_information': 'old expectation'}, {'recommended_action_families': []}, {'card_profile': 'hypothesis_cards'}])
def test_mixed_current_and_historical_forms_fail_before_reading_a_wrong_shape(extra):
    with pytest.raises(ValueError):
        _reconstruct(HypothesisCard, {**to_jsonable(fresh()), **extra})

@pytest.mark.parametrize('origin', [{}, {'reference_view_id': 'old-view', 'bindings': {'R1': ref()}}])
def test_new_alias_preserves_complete_description_wrappers_and_empty_origin(origin):
    raw = {**to_jsonable(fresh()), 'reference_origin': origin}
    card = _reconstruct(HypothesisCard, raw)
    assert type(card) is AliasedHypothesisCard and len(fields(AliasedHypothesisCard)) == 9
    assert to_jsonable(card) == raw
    output = PlannerOutput(True, False,  None, [card], 'Recorded plan', '{}', {})
    assert to_jsonable(_reconstruct(PlannerOutput, to_jsonable(output))) == to_jsonable(output)
