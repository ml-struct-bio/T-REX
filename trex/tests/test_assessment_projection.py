"""The shared assessment projection preserves assessment facts, signatures and projection lifetimes."""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex.schemas import HypothesisCard, to_jsonable
from trex.candidate_hypotheses import hypothesis_ref
from trex import assessment_memory as memory
from trex.execution import campaign_runtime as runtime
from trex.tests.fixtures.campaign_control import campaign, built

def sample():
    origin = '11111111-1111-4111-8111-111111111111'
    hypotheses = [HypothesisCard(hypothesis_id=qid,tick_created=1,description=qid,evidence_refs=[],proposals=[]) for qid in ('first','second','unlinked')]
    refs = {h.hypothesis_id:hypothesis_ref(h,archive_id=origin).to_dict() for h in hypotheses}
    def approved(*ids): return {'hypothesis_refs':[refs[qid] for qid in ids]}
    def request(qid): return {'hypothesis_id':qid,'hypothesis_ref':refs[qid]}
    state = {'archive_id':origin,'batches':{
        'z':{'approved_candidate':approved('first','first','second'),'observation_ids':['missing','o','o'],'final_rows':[{'source_ref':{'x':1}},{'source_ref':None}]},
        'a':{'approved_candidate':approved('second'),'dispatch_state':'pending'},
        'unrelated':{'approved_candidate':{'hypothesis_refs':[]}}},
        'obligations':{'o':{'status':'pending'}},
        'advisory_observations':{
        'z':{'requests':[request('first'),request('first'),request('second')],'status':'pending'},
        'a':{'requests':[request('second')],'status':'complete'},'unrelated':{'requests':[]}}}
    histories = {h.hypothesis_id:[{'assessment':'mixed','scope_ref':refs[h.hypothesis_id],
        'evidence_signature':memory.evidence_signature(h,state),'evidence_refs':[{'source':'contrary'}]}] for h in hypotheses}
    return hypotheses,state,histories

@pytest.mark.parametrize('change', ['unchanged', 'late', 'native', 'advisory', 'unrelated', 'revision', 'removed'])
def test_shared_projection_exact_parity_and_no_stale_cache(change):
    (hypotheses, state, histories) = sample()
    old = deepcopy(state)
    first = memory.project_views(iter(hypotheses), state, histories=histories)
    if change == 'late':
        state['obligations']['missing'] = {'status': 'complete', 'receipt_ref': {'late': True}}
    elif change == 'native':
        state['batches']['z']['final_rows'].append({'source_ref': {'new': True}})
    elif change == 'advisory':
        state['advisory_observations']['z']['status'] = 'complete'
    elif change == 'unrelated':
        state['batches']['unrelated']['dispatch_state'] = 'closed'
    elif change == 'revision':
        state['revision'] = 99
    elif change == 'removed':
        del state['batches']['z']
    expected = {h.hypothesis_id: memory.view(h, state, history=histories[h.hypothesis_id]) for h in hypotheses}
    source = deepcopy(state)
    current = memory.project_views(hypotheses, state, histories=histories)
    assert current == expected and state == source
    assert memory.project_views(hypotheses, old, histories=histories) == first
    assert memory.project_views(hypotheses, deepcopy(state), histories=histories) == current
    assert memory.project_views([], state) == {}
    assert first['unlinked'] == current['unlinked']
    if change in {'unrelated', 'revision', 'unchanged'}:
        assert current == first
    else:
        assert current['first'] != first['first']
        assert current['first']['scientific_assessment']['latest']['review_status'] == 'needs_review'
    current['first']['scientific_assessment']['latest']['assessment'] = 'unresolved'
    assert histories['first'][0]['assessment'] == 'mixed'

def test_runtime_uses_single_visible_projection_and_disabled_profile_skips_it(campaign,monkeypatch):
    (adapter,evidence) = campaign
    (original,_) = built(evidence)
    adapter.archive.append(original)
    adapter.archive.append(replace(original,hypothesis_id='second'))
    calls=[]
    real=memory.project_views
    def tracked(hypotheses,state,**kwargs):
        hypotheses=list(hypotheses)
        calls.append([h.hypothesis_id for h in hypotheses])
        result=real(hypotheses,state,**kwargs)
        histories=kwargs.get('histories') or {}
        assert result == {h.hypothesis_id:memory.view(h,state,history=histories.get(h.hypothesis_id,[])) for h in hypotheses}
        return result
    monkeypatch.setattr(memory,'project_views',tracked)
    monkeypatch.setenv('TREX_ASSESSMENT_PROFILE',memory.PROFILE)
    projected=runtime.project(adapter,evidence)
    assert len(calls)==1 and set(calls[0])=={original.hypothesis_id,'second'}
    assert all('assessment_evidence_signature' in q for q in projected['active_question_memory'])
    monkeypatch.setenv('TREX_ASSESSMENT_PROFILE','legacy')
    disabled=runtime.project(adapter,evidence)
    assert len(calls)==1
    assert all('assessment_evidence_signature' not in q for q in disabled['active_question_memory'])
