"""Selected prior facts survive final packing; they never become observations."""
import copy
import json
from pathlib import Path

import pytest

from trex.identity import digest
from trex.target_context import load_context, prompt_view, direct_prior_view
from trex.tests.fixtures.trimer_target_context import trimer_context, write_context


def reviewed(goals=True):
    data = trimer_context()
    data['objectives']['allocation'] = {'profile': 'su_per_worker_gpu_hour'}
    data['objectives']['secondary_goals'] = ([{
        'id': 'ph', 'description': 'Matched pH comparison'}] if goals else [])
    data['claims'] = [
        {'id': 'common', 'scope': 'specification', 'source_ids': ['fixture'],
         'text': 'The model omits glycans; experimental binding is unmeasured.'},
        {'id': 'ph', 'scope': 'hypothesis', 'source_ids': ['fixture'], 'goal_ids': ['ph'],
         'text': 'Histidine contacts alone do not establish pH-selective binding.'},
        {'id': 'mouse', 'scope': 'reference', 'source_ids': ['fixture'], 'goal_ids': ['mouse'],
         'text': 'A reference antibody bound mouse; this is not a result for our design.'}]
    return data


@pytest.mark.parametrize('goals', [False, True])
def test_new_authoring_scopes_and_goal_independent_background(tmp_path, monkeypatch, goals):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    source = reviewed(goals)
    data, sha = load_context(write_context(tmp_path / 'context.json', source))
    view = prompt_view(data, sha)
    assert [c['id'] for c in view['claims']] == (['common', 'ph'] if goals else ['common'])
    assert view['claims'] == [c for c in source['claims'] if c['id'] == 'common' or (goals and c['id'] == 'ph')]
    assert view['objectives']['constraints'] == source['objectives']['constraints']
    assert data == source


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_static_and_core_packing_preserve_selected_claim_content_and_provenance(monkeypatch, role):
    from trex.tests.fixtures.context_restructure import role_body
    from trex.llm import context_blocks
    from trex.llm.context_packing import pack_request
    from trex.decision_context import core_view
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setattr(context_blocks, 'BUDGETS', {
        r: {**values, 'S': 1000} for r, values in context_blocks.BUDGETS.items()})
    source = reviewed()
    prior = prompt_view(source, digest(source))
    body, system = role_body(role, dict(n_rows=100, n_decisions=12, n_cards=2),
                             mutate=lambda ctx: ctx.update(reviewed_priors=prior,
                                 goal={**ctx["goal"], "secondary_goals": source["objectives"]["secondary_goals"]}))
    original = copy.deepcopy(body)
    request = pack_request(body, system, role=role)
    sent = json.loads(request['validation_payload'])['task_context']['reviewed_priors']
    assert sent['claims'] == prior['claims']
    assert sent['sources'] == prior['sources']
    assert sent['sha256'] == prior['sha256'] and body == original
    direct = core_view(body['task_context'], supervisor=role == 'supervisor')['reviewed_priors']
    assert direct['claims'] == prior['claims'] and direct['sources'] == prior['sources']
    with pytest.raises(ValueError, match='Mandatory context'):
        pack_request(body, system, max_bytes=1000, role=role)
