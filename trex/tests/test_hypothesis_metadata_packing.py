"""Card compaction never adds the campaign-owned target, card-profile or reference-origin metadata."""
from copy import deepcopy
from trex.llm.context_packing import _hypotheses

def card(hypothesis_id):
    parent = {'archive_id': 'run', 'kind': 'result', 'local_id': 'parent'}
    return {'hypothesis_id': hypothesis_id, 'intent': 'evidence_acquisition', 'description': 'Compare the retained parent across the requested states. State-specific confidence for the same sequence will guide the next comparison.', 'proposals': [{'method_family': 'proteinmpnn_redesign', 'config_delta': {}, 'execution_parent_ref': parent}], 'comparison_refs': [{'ref': parent, 'primary': True}], 'requested_observations': [{'request_id': 'observe', 'kind': 'target_panel'}]}

def test_current_card_compaction_does_not_reintroduce_absent_metadata():
    original = card('current')
    before = deepcopy(original)
    payload = {'hypotheses': [original]}
    receipt = _hypotheses(payload)
    compact = payload['hypotheses'][0]
    assert receipt['stubbed'] == 1
    assert not {'target_id', 'card_profile', 'reference_origin'} & compact.keys()
    assert compact == {**before, 'stub': True}
    assert original == before
