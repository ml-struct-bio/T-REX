"""Campaign evidence and prompt contracts, as failure boundaries.

No provider calls.
"""
from __future__ import annotations
import copy
import importlib.util
import json
import re
from dataclasses import replace
from pathlib import Path
import pytest
from trex import campaign_contract, planner, supervisor
pass
from trex.decision_context import evidence_view, prompt_view
from trex.evidence_selection import route_key, select_examples
from trex.identity import digest
from trex.prompt_catalog import PROMPT_FLOW, build_prompt_catalog, render_prompt_catalog
from trex.tests.fixtures.prompt_snapshots import pin_snapshot_discovery
from trex.tests.fixtures.campaign_control import bridge, campaign, card
from trex.tests.fixtures.planner_parsing import _empty_evidence
ROOT = Path(__file__).resolve().parents[2]
# Checked-in campaign prompt snapshots (campaign roles only; no campaign Critic).
CAMPAIGN_PROMPT_SNAPSHOTS = {'target_frame_campaign': 'target_frame_prompts_snapshot.txt'}

def _norm(text):
    return re.sub('\\s+', ' ', text).strip()

def test_campaign_evidence_view_omits_legacy_exemplars_and_names_tm_threshold(campaign):
    (_, evidence) = campaign
    evidence = replace(evidence, design_examples=[{'x': 1}], structural_diversity_profile='tm_score_0_6')
    view = evidence_view(evidence)
    assert 'examples' not in view and 'exemplars' not in view
    assert view['presentation']['omitted_collections'] == ['design_examples']
    assert 'strict_su_live_recent_count' not in view and view['structural_tm_score'] == 0.6
    legacy = evidence_view(replace(evidence, structural_diversity_profile='legacy'))
    assert legacy['structural_tm_score'] is None
    payload = json.loads(planner.build_user_prompt(evidence, [], []))
    assert 'exemplars' not in payload['evidence'] and 'examples' not in payload['evidence']


def test_only_executable_observation_entries_enable_requests(campaign, monkeypatch):
    (_, evidence) = campaign
    ctx = copy.deepcopy(evidence.task_context)
    ctx['observation_protocols'] = {'canonical_af2_target_aligned': {'kind': 'af2_refold', 'qualified': True}, 'mouse_v1': {'kind': 'mouse_refold', 'qualified': True}, 'full_ecd_v1': {'kind': 'complex_prediction', 'qualified': False}, 'frame_L_off': {'kind': 'af2_refold', 'qualified': True, 'executable': False}}
    view = prompt_view(ctx)
    table = view['observation_protocols']
    canonical = ('canonical_af2_target_aligned')
    assert set(table) == {canonical, 'mouse_v1', 'full_ecd_v1', 'frame_L_off'}
    assert {pid for (pid, entry) in table.items() if entry['executable']} == {canonical}
    assert table[canonical]['input_forms'] == ['generated_descendants', 'input_ref']
    reasons = {pid: row['unavailable_reason'] for (pid, row) in table.items() if not row['executable']}
    assert reasons == {'mouse_v1': 'unregistered_protocol', 'full_ecd_v1': 'unregistered_protocol', 'frame_L_off': 'explicitly_not_executable'}
    assert 'unavailable_observation_protocols' not in view
    assert all((table[pid]['executable'] is False for pid in reasons))
    ctx['observation_protocols']['full_ecd_v1']['registered'] = True
    reasons = {pid: row['unavailable_reason'] for (pid, row) in prompt_view(ctx)['observation_protocols'].items() if not row['executable']}
    assert reasons['full_ecd_v1'] == 'unqualified_protocol'
    for cap in ctx['capabilities'].values():
        cap['executable'] = False
    view = prompt_view(ctx)
    assert view['observation_protocols'][canonical]['input_forms'] == ['input_ref']
    assert set(ctx['observation_protocols']) == {'canonical_af2_target_aligned', 'mouse_v1', 'full_ecd_v1', 'frame_L_off'}
    ctx['observation_protocols'] = {'frame_L_gen': {'kind': 'af2_refold', 'qualified': True}}
    monkeypatch.setitem(campaign_contract.OBSERVATION_EXECUTION_PATHS, 'af2_refold', ('generated_descendants',))
    view = prompt_view(ctx)
    assert view['observation_protocols'] == {'frame_L_gen': {'kind': 'af2_refold', 'qualified': True, 'input_forms': [], 'executable': False, 'unavailable_reason': 'no_executable_generation_method'}}
    assert set(ctx['observation_protocols']) == {'frame_L_gen'}
    prompt = planner.planner_system_prompt()
    assert 'input_ref OR' not in prompt and 'unavailable_observation_protocols' not in prompt
    assert 'observation_protocols' in prompt and 'executable:false' in prompt

def test_previous_rejections_are_rendered_with_citable_refs(campaign):
    (_, evidence) = campaign
    ctx = copy.deepcopy(evidence.task_context)
    ref = {'archive_id': ctx['archive_id'], 'kind': 'receipt', 'local_id': 'rejection:1', 'row_sha256': 'c' * 64}
    ctx['previous_rejections'] = {'items': [{'detail_ref': ref, 'code': 'stale_snapshot', 'reason': 'fixture'}], 'shown': 1, 'total': 1}
    view = prompt_view(ctx)
    assert view['previous_rejections']['items'][0]['code'] == 'stale_snapshot'
    assert ref in view['detail_refs']
    assert 'previous_rejections' in planner.planner_system_prompt()
    assert 'previous_rejections' in supervisor.supervisor_system_prompt()
PROBE_PHRASES = ['not commands', 'Low evidence', 'pending evaluation', 'opportunity cost', 'marginal', 'next review', 'unselected tail', 'timeout', 'TM0.6', 'exploratory', 'not performance evidence', 'pKa', 'token variants']
SUPERVISOR_ONLY_ALLOCATION = 'Propose an allocation increment within the fixed campaign ceiling and a next review point; cite'

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_target_frame_prompts_keep_plan_contract_except_removed_proton_gates(monkeypatch, role):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    prompt = _norm(campaign_contract.system_prompt(role))
    from trex.tests.fixtures.method_prompt_wording import approved_method_wording
    # Target-specific goals live in the saved example, not in the common defaults.
    from trex.prompt_resources import text
    assert 'task_context.goal' in prompt and 'task_context.target' in prompt
    for forbidden in ('pH 6.5 ON',):
        assert forbidden not in prompt
    common = _norm(text('campaign_contract.CONTRACT_6_3'))
    for clause in ('Planning is asynchronous.', 'A completed tranche is not a fully measured candidate pool.',
                   'Native rejection is not canonical failure;',
                   'Compare only compatible observations; cite receipt IDs for numerical claims.'):
        assert clause in common and clause in prompt
    assert 'separately qualified PH-P1 parent' not in prompt
    assert 'A matched lambda-zero control is optional.' not in prompt
    assert 'pKa' not in prompt and 'token variants' not in prompt

def test_target_frame_contract_names_the_configured_su_tm(monkeypatch):
    from trex import diversity_profile
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    monkeypatch.setattr(diversity_profile, 'configured_su_tm', 0.75)  # monkeypatch resets it after the test
    prompt = campaign_contract.system_prompt('supervisor')
    assert 'Structural clustering uses TM0.75;' in prompt and 'TM0.6' not in prompt

def test_prior_prediction_forms_are_preserved_as_prose_without_invented_magnitude(campaign):
    (_, evidence) = campaign
    ref = evidence.task_context['input_rows'][0]['ref']
    from trex.identity import RecordRef
    value = card(evidence)
    value.update(intent='structural_improvement', comparison_refs=[{'ref': ref}])
    expectations = [{'pLDDT': {'direction': 'increase', 'baseline_refs': [RecordRef(**ref).key]}}, {'pLDDT': {'direction': 'increase', 'min_absolute_delta': 2.0, 'baseline_refs': [RecordRef(**ref).key]}}, [{'axis': 'pLDDT', 'direction': 'increase', 'min_absolute_delta': 2.0, 'min_relative_deficit_reduction': None, 'baseline_refs': [RecordRef(**ref).key]}]]
    description = value['description']
    for expectation in expectations:
        value['description'] = description + '\nPrediction: ' + json.dumps(expectation, sort_keys=True, ensure_ascii=False)
        obj = {'abstain': False, 'confidence': 0.5, 'rationale': 'x', 'cards': [value]}
        before = copy.deepcopy(obj)
        assert planner._validate_schema(obj, allowed_evidence_refs=None) == (True, '')
        h = planner._materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
        assert not hasattr(h, 'predicted_metric_changes')
        assert json.dumps(expectation, sort_keys=True, ensure_ascii=False) in h.description
        assert obj == before
    assert '0.1' not in json.dumps(expectations[0])

def test_legacy_dict_form_coercion_unchanged(monkeypatch):
    from trex.tests.fixtures.planner_parsing import _valid_card
    value = _valid_card()
    value['predicted_metric_changes'] = {'iPAE': {'direction': 'decrease'}}
    obj = {'abstain': False, 'confidence': 0.5, 'rationale': 'No inferred magnitude', 'cards': [value]}
    before = copy.deepcopy(obj)
    ok, why = planner._validate_schema(obj)
    assert not ok and 'predicted_metric_changes' in why and 'Unexpected hypothesis fields' in why
    assert obj == before
    assert '0.1' not in json.dumps(obj)

def test_scrmsd_exclusive_boundary_is_not_a_pass(monkeypatch):
    from trex.evidence_reducer import ReducerConfig, build_axis_stat, label_axis
    from trex.schemas import ResultRecord
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    assert label_axis(1.5, 1.5, 'decrease', 0.3, exclusive=True) == ('near_pass', 0.0)
    assert label_axis(1.5, 1.5, 'decrease', 0.3) == ('near_pass', 0.0)
    assert label_axis(1.5, 1.5, 'decrease', 0.3, exclusive=False) == ('pass', 0.0)
    assert label_axis(1.4999, 1.5, 'decrease', 0.3, exclusive=True) == ('pass', 0.0)
    assert label_axis(7 / 31, 7 / 31, 'decrease', 0.05)[0] == 'pass'
    rec = lambda rid, rmsd: ResultRecord(rid, [], 't', 'structure_refilter',  {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': rmsd},   0.05, 'ok')
    stat = build_axis_stat([rec('a', 1.5), rec('b', 1.2)], 'binder_scRMSD', ReducerConfig())
    assert stat.pass_count == 1 and stat.near_pass_count == 1
    assert build_axis_stat([rec('a', 7 / 31)], 'iPAE', ReducerConfig()).pass_count == 1

def test_historical_prior_audit_is_computed_from_actual_state(tmp_path, monkeypatch):
    from trex.cross_campaign_memory import _load_memory, cross_campaign_memory_prompt_audit
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    assert cross_campaign_memory_prompt_audit() is None
    path = tmp_path / 'memory.json'
    path.write_text(json.dumps({'schema': 'trex.cross-campaign-memory', 'scope': {}, 'usage_contract': {}, 'stable_core': {}, 'contextual_design_memory': []}))
    monkeypatch.setenv('TREX_CROSS_CAMPAIGN_MEMORY', str(path))
    _load_memory.cache_clear()
    audit = cross_campaign_memory_prompt_audit()
    assert audit['configured'] and audit['loaded'] and audit['selected_for_prompt']
    path.write_text(json.dumps({'schema': 'trex.unrelated-memory'}))
    broken = cross_campaign_memory_prompt_audit()
    assert broken['configured'] and (not broken['loaded']) and (not broken['selected_for_prompt'])
    assert 'prompt_projection_sha256' not in broken and 'trex.cross-campaign-memory' in broken['load_error']
    path.unlink()
    missing = cross_campaign_memory_prompt_audit()
    assert missing['loaded'] is False and missing['selected_for_prompt'] is False

def _row(n, family, *, source=None):
    bins = {'refilter_source_family': source} if source else {}
    return {'ref': {'archive_id': 'a', 'kind': 'result', 'local_id': str(n), 'row_sha256': f'{n:064x}'}, 'family': family, 'bins': bins, 'metrics': {}}

def test_new_route_stream_offers_only_unrepresented_routes():
    (old_b, old_c) = (_row(0, 'complexa_mcts'), _row(1, 'structure_refilter', source='pxdesign'))
    rows = [old_b, old_c, *[_row(n, 'complexa_beam') for n in range(2, 12)]]
    (chosen, reasons, receipt) = select_examples(rows, dependencies=set(), admitted=set(), limit=6)
    new_route = [r for r in chosen if reasons[digest(r['ref'])] == 'new_route_observation']
    assert {route_key(r)[0] for r in new_route} == {'complexa_beam', 'complexa_mcts', 'pxdesign'}
    assert len(new_route) == 3
    fill = [r for r in chosen if reasons[digest(r['ref'])] == 'recent_observation_fill']
    assert len(fill) == 3 and all((r['family'] == 'complexa_beam' for r in fill))
    assert receipt['route_coverage'] == {'known_total': 3, 'shown': 3, 'omitted': 0}
    (chosen, reasons, _) = select_examples(rows, dependencies=set(), admitted=set(), limit=3)
    assert set(reasons.values()) == {'new_route_observation'}

def test_target_frame_spec_copies_match(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    contract = json.loads((ROOT / 'trex/data/config/trex/target_frame_campaign.json').read_text())
    assert json.loads((ROOT / 'config/trex/target_frame_campaign.json').read_text()) == contract
    assert campaign_contract.specification()['controller']['reasoning_roles'] == ['planner', 'supervisor']

@pytest.mark.parametrize('profile', sorted(CAMPAIGN_PROMPT_SNAPSHOTS))
def test_campaign_prompt_snapshots_match_runtime(monkeypatch, profile):
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    pin_snapshot_discovery(monkeypatch)
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    rendered = render_prompt_catalog(('planner', 'supervisor'))
    name = CAMPAIGN_PROMPT_SNAPSHOTS[profile]
    source = (ROOT / 'trex/tests/fixtures/snapshots' / name).read_text()
    assert rendered == source, f'trex/tests/fixtures/snapshots/{name} is stale; regenerate with TREX_CAMPAIGN_GOAL_PROFILE={profile} python scripts/all_prompts.py --role campaign'
    flows = [line for line in rendered.splitlines() if line.startswith('Prompt flow:')]
    assert len(flows) == 2 and (not any(('critic' in line for line in flows)))
    assert '\nCRITIC\n' not in rendered

def test_campaign_prompt_flow_has_no_critic_feedback(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    catalog = build_prompt_catalog()
    for role in ('planner', 'supervisor'):
        assert not any(('critic' in step for step in catalog['roles'][role]['flow']))

@pytest.mark.parametrize('value,accepted', [(False, True), (0, True), (True, False), (1, False), ('0', False), (0.0, False)])
def test_policy_critic_zero_is_accepted_as_false(value, accepted):
    from trex.campaign.config import ConfigError, _policy_critic
    if accepted:
        assert _policy_critic({'critic': value}) is False
    else:
        with pytest.raises(ConfigError, match='Critic is not supported|must be'):
            _policy_critic({'critic': value})
