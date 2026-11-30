"""Archive ownership of pending display and historical retirement protection.

Real fixture admission, ledger and context readers run on CPU. Foreign sources
are deliberate adversarial ledger mutations; these tests perform no GPU work.
"""

from trex.tests.fixtures.tranche_controller import bridge
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex.candidate_hypotheses import hypothesis_ref
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.schemas import to_jsonable
from trex.tests.fixtures.campaign_control import action, built, campaign, launch
from trex.tests.fixtures.observations_request_lifecycle import admit, item, obs, ref_of
FOREIGN = '22222222-2222-4222-8222-222222222222'

def _batch(campaign, source):
    (adapter, evidence) = campaign
    (h, candidate) = built(evidence)
    adapter.archive.append(h)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='pending-scope', selected_launches=[launch(candidate)])
    if source != 'local':
        refs = [hypothesis_ref(h, archive_id=FOREIGN)]
        if source == 'mixed':
            refs.extend(candidate.hypothesis_refs)
        raw = to_jsonable(replace(candidate, hypothesis_refs=refs))
        adapter.ledger._mutate('fixture_foreign_question_source', {}, lambda s: s['batches'][candidate.candidate_id].update(approved_candidate=raw))
    return (adapter, evidence, h)

@pytest.mark.parametrize('source,expected', [('local', True), ('foreign', False), ('mixed', True)])
def test_pending_batch_display_respects_source_origin(campaign, source, expected):
    (adapter, evidence, h) = _batch(campaign, source)
    before = deepcopy(adapter.ledger.read())
    context = runtime.project(adapter, evidence)
    q = next((q for q in context['active_question_memory'] if q['hypothesis_id'] == h.hypothesis_id))
    assert (q['retention_reason'] == 'pending_execution') is expected
    assert adapter.ledger.read() == before

@pytest.mark.parametrize('source,expected', [('local', True), ('foreign', False), ('mixed', True), ('missing_ref', False)])
def test_pending_advisory_display_respects_source_origin(obs, source, expected):
    (adapter, evidence) = obs
    (h, _) = built(evidence)
    adapter.archive.append(h)
    result = admit(adapter, evidence, [item(ref_of(evidence), hypothesis_id=h.hypothesis_id)], 'pending-observation', 'pending-observation-decision')
    oid = result['observation_requests'][0]['observation_id']

    def change(state):
        requests = state['advisory_observations'][oid]['requests']
        assert requests and requests[0]['hypothesis_id'] == h.hypothesis_id
        if source == 'missing_ref':
            requests[0].pop('hypothesis_ref', None)
        elif source in {'foreign', 'mixed'}:
            local = deepcopy(requests[0])
            requests[0]['hypothesis_ref'] = hypothesis_ref(h, archive_id=FOREIGN).to_dict()
            if source == 'mixed':
                requests.append(local)
    adapter.ledger._mutate('fixture_advisory_question_source', {}, change)
    before = deepcopy(adapter.ledger.read())
    context = runtime.project(adapter, evidence)
    q = next((q for q in context['active_question_memory'] if q['hypothesis_id'] == h.hypothesis_id))
    assert (q['retention_reason'] == 'pending_execution') is expected
    assert adapter.ledger.read() == before

@pytest.mark.parametrize('profile', ['legacy', 'advisory'])
def test_pending_source_filter_keeps_assessment_profile_unchanged(campaign, monkeypatch, profile):
    from trex import assessment_memory
    monkeypatch.setenv('TREX_ASSESSMENT_PROFILE', profile)
    (adapter, evidence, h) = _batch(campaign, 'foreign')
    context = runtime.project(adapter, evidence)
    q = next((q for q in context['active_question_memory'] if q['hypothesis_id'] == h.hypothesis_id))
    assert q['retention_reason'] != 'pending_execution'
    assert assessment_memory.enabled() == (profile in {'advisory', 'advisory'})
