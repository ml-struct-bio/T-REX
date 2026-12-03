"""Single narrative and comparison-role metadata keep exact evidence bindings."""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import replace
import json
import pytest
from trex import assessment_memory as memory
from trex.decision_context import compact_question, hypothesis_stub, question_stub, prompt_view
from trex.decision_dependencies import _refs
from trex.execution import campaign_runtime as runtime
from trex.identity import RecordRef, digest
from trex.llm.context_packing import _hypotheses, _core_hypotheses, _core_minimum, _core_emergency
from trex.reference_transport import AliasDialogue, restore, origin
from trex.schemas import HypothesisCard, to_jsonable
from trex.supervisor import _hypothesis_for_prompt, _contract_for_prompt
from trex.tests.fixtures.campaign_control import campaign
DESCRIPTION = 'Would the proposed setting improve useful yield?\nA prior route repeated structures; compare observed novelty, canonical quality and cost. An adverse result should redirect effort. R1 is quoted in its original recorded view. ' * 5
OLD = {'claim', 'rationale', 'primary_comparison_ref', 'decision_question', 'reasoning_trace'}

def ref(name):
    return {'archive_id': '11111111-1111-4111-8111-111111111111', 'kind': 'result', 'local_id': name, 'row_sha256': digest(name)}

def current(comparisons=None):
    return HypothesisCard('description-card', 1, DESCRIPTION, ['evidence'], proposals=[{'method_family': 'rfd4_proteina', 'config_delta': {'backbone_tsr_k': 8}}], comparison_refs=[{'ref': ref('a')}, {'ref': ref('b'), 'primary': True}] if comparisons is None else comparisons)

@pytest.mark.parametrize('profile', ['structural_campaign', 'target_frame_campaign'])
def test_full_stub_core_and_minimum_keep_one_complete_description_and_comparison_roles(monkeypatch, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    h = current()
    raw = to_jsonable(h)
    before = deepcopy(raw)
    full = _hypothesis_for_prompt(h)
    payload = {'task_context': {'profile': profile}, 'hypotheses': [full]}
    for view in (full, hypothesis_stub(raw), compact_question(raw), question_stub(raw)):
        assert view['description'] == DESCRIPTION
        assert view['comparison_refs'] == h.comparison_refs
        assert not OLD & view.keys()
    _hypotheses(payload)
    _core_hypotheses(payload)
    assert payload['hypotheses'][0]['description'] == DESCRIPTION
    assert payload['hypotheses'][0]['comparison_refs'] == h.comparison_refs
    payload['task_context']['presentation'] = {'form': 'packed_core'}
    payload['active_hypotheses'] = {'items': [hypothesis_stub(raw)], 'total': 1, 'shown': 1, 'omitted': 0}
    _core_minimum(payload)
    assert payload['active_hypotheses']['items'][0]['description'] == DESCRIPTION
    prior_memory = deepcopy(payload['active_hypotheses'])
    _core_emergency(payload)
    assert payload['hypotheses'][0]['description'] == DESCRIPTION
    shown = payload['active_hypotheses']
    if shown.get('omitted_by_packing'):
        assert shown['sha256'] == digest(prior_memory) and 'items' not in shown
    else:
        assert shown == prior_memory
    assert not OLD & payload['hypotheses'][0].keys()
    assert to_jsonable(h) == before
    contract = _contract_for_prompt({'description': DESCRIPTION, 'execution_parent_ref': None})
    assert contract['description'] == DESCRIPTION and 'execution_parent_ref' in contract

def test_wrapped_aliases_restore_identity_order_and_primary_without_rewriting_prose():
    refs = [ref('a'), ref('b')]
    dialogue = AliasDialogue({'snapshot_id': 'snapshot', 'detail_refs': refs}, 'planner', call_id='call')
    body = {'task_context': {'input_rows': [{'ref': r, 'metrics': {'iPAE': 5.0}} for r in refs]}}
    request = dialogue.encode({'payload': json.dumps(body), 'validation_payload': json.dumps(body), 'system': 'Review'})
    receipt = request['reference_transport']
    aliases = [dialogue.by_ref[digest(r)] for r in refs]
    card = {'description': DESCRIPTION, 'comparison_refs': [{'ref': aliases[0], 'primary': False}, {'ref': aliases[1], 'primary': True}]}
    response = {'reference_view_id': receipt['reference_view_id'], 'cards': [card]}
    before = deepcopy(response)
    (restored, usage) = restore(response, receipt, role='planner')
    result = restored['cards'][0]
    assert result['description'] == DESCRIPTION
    assert result['comparison_refs'] == [{'ref': refs[0], 'primary': False}, {'ref': refs[1], 'primary': True}]
    assert not usage['rejections'] and response == before
    saved = origin(card, receipt)
    assert saved['bindings'] == dict(zip(aliases, refs))
    assert not any(('primary' in value for value in saved['bindings'].values()))
    bad = deepcopy(response)
    bad['cards'][0]['comparison_refs'][0]['ref'] = 'R9999'
    (rejected, audit) = restore(bad, receipt, role='planner')
    assert rejected['cards'] == [] and audit['rejections']

@pytest.mark.parametrize('malformed', [None, 7, {}, [None], [{'primary': True}], [{'ref': 7}]])
def test_prevalidation_discovery_does_not_repair_or_crash_on_bad_wrappers(malformed):
    value = {'description': DESCRIPTION, 'comparison_refs': malformed}
    before = deepcopy(value)
    assert _refs(value) == []
    assert value == before

def test_dependencies_and_runtime_lookup_use_bare_exact_refs_not_role_wrappers(campaign):
    (adapter, evidence) = campaign
    context = runtime.project(adapter, evidence)
    parent = context['input_rows'][0]['ref']
    h = current([{'ref': parent, 'primary': True}])
    adapter.archive.append(h)
    context = runtime.project(adapter, evidence)
    question = next((q for q in context['active_question_memory'] if q['hypothesis_id'] == h.hypothesis_id))
    assert question['dependencies'] == [parent] and (not question['unresolved_dependencies'])
    assert _refs(to_jsonable(h)) == [parent]
    assert question['comparison_refs'] == h.comparison_refs and question['description'] == DESCRIPTION
    assert not OLD & question.keys()
    assert any((row['ref'] == parent for row in prompt_view(context)['input_rows']))
    row = runtime.load_snapshot(adapter, context['snapshot_id']).resolve(RecordRef(**question['detail_ref']))
    assert row == to_jsonable(h) and digest(row) == question['detail_ref']['row_sha256']

def test_primary_role_is_not_new_observation_but_exact_question_revision_needs_review():
    h=current();state={'archive_id':ref('a')['archive_id']}
    changed=replace(h,comparison_refs=[{'ref':ref('a'),'primary':True},{'ref':ref('b')}])
    assert memory.evidence_signature(h,state)==memory.evidence_signature(changed,state)
    scope=RecordRef(state['archive_id'],'hypothesis',h.hypothesis_id,digest(to_jsonable(h))).to_dict()
    update={'question_id':h.hypothesis_id,'assessment':'mixed','reason':'Needs a matched observation',
        'evidence_refs':[],'scope_ref':scope,'evidence_signature':memory.evidence_signature(h,state)}
    _, history=memory.commit_updates([update],[h],archive_id=state['archive_id'],author_call_id='call',created_at=1.)
    assert memory.view(changed,state,history=history)['scientific_assessment']['latest']['review_status']=='needs_review'
