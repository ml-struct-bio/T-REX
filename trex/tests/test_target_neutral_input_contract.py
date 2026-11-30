"""Malformed target metadata never becomes a validated generic campaign fact."""
import csv
import hashlib
import json
from dataclasses import replace

import pytest

from trex import campaign_entry as ce
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa:F401


def files(config):
    return config.parent / 'map.tsv', config.parent / 'context.json'


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter='\t'))


def write_rows(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def profile(config):
    definition = ce.load_definition(config)
    ce.check_target(definition)
    return ce.build_target_profile(definition)


@pytest.mark.parametrize('defect', ['duplicate', 'shift', 'zero', 'negative', 'text', 'aa', 'missing', 'mature_zero'])
def test_reject_bad_numbering_before_qualification(target_campaign, defect):
    config = target_campaign()
    path, _ = files(config)
    rows = read_rows(path)
    if defect == 'duplicate':
        rows.append({**rows[0], 'uniprot_position': '999'})
    elif defect == 'missing':
        rows.pop(0)
    elif defect == 'aa':
        rows[0]['canonical_aa'] = 'G'
    elif defect == 'mature_zero':
        rows = [{**row, 'mature_position': '0'} for row in rows]
    else:
        rows[0]['uniprot_position'] = {'shift':'1021', 'zero':'0', 'negative':'-1', 'text':'1.5'}[defect]
    write_rows(path, rows)
    with pytest.raises(ce.PrepareError):
        profile(config)


def test_unknown_mature_stays_unknown_and_explicit_value_is_preserved(target_campaign):
    config = target_campaign()
    before = profile(config)
    assert all('mature' not in row for row in before['residue_mapping'])
    path, _ = files(config)
    write_rows(path, [{**row, 'mature_position': str(i)} for i, row in enumerate(read_rows(path), 1)])
    after = profile(config)
    assert [r['mature'] for r in after['residue_mapping']] == list(range(1, 9))
    assert [r['canonical'] for r in after['residue_mapping']] == list(range(21, 29))
    assert before['mapping_sha256'] != after['mapping_sha256']


def test_unobserved_annotation_rows_do_not_remove_required_prepared_coverage(target_campaign):
    config = target_campaign()
    path, _ = files(config)
    rows = read_rows(path)
    original = profile(config)
    unobserved = {**rows[0], 'prepared_position':'', 'uniprot_position':'20'}
    write_rows(path, [unobserved, *rows])
    assert profile(config) == original
    # Blank physical key cannot substitute for an actual PDB residue's mapping.
    write_rows(path, [unobserved, *rows[1:]])
    with pytest.raises(ce.PrepareError, match='does not cover'):
        profile(config)


def test_discontinuous_reference_is_explicit_and_not_an_inferred_offset(target_campaign):
    config = target_campaign()
    path, ctx = files(config)
    positions = [21, 22, 23, 41, 42, 80, 81, 82]
    data = json.loads(ctx.read_text())
    data['target']['canonical_positions_by_chain'] = {'A': positions}
    ctx.write_text(json.dumps(data))
    write_rows(path, [{**row, 'uniprot_position': str(p)} for row, p in zip(read_rows(path), positions)])
    assert [r['canonical'] for r in profile(config)['residue_mapping']] == positions
    from trex.target_context import load_context, prompt_view
    context, sha = load_context(ctx)
    rendered = prompt_view(context, sha)
    assert 'canonical_positions_by_chain' not in json.dumps(rendered)
    assert rendered['target']['canonical_numbering'].startswith('explicit')


@pytest.mark.parametrize('positions', [[1], [True,2,3,4,5,6,7,8], [0,2,3,4,5,6,7,8]])
def test_invalid_explicit_reference_rejected(target_campaign, positions):
    config = target_campaign()
    _, ctx = files(config)
    data = json.loads(ctx.read_text())
    data['target']['canonical_positions_by_chain'] = {'A': positions}
    ctx.write_text(json.dumps(data))
    with pytest.raises(ce.PrepareError, match='canonical reference'):
        profile(config)


def test_explicit_repeated_reference_does_not_require_one_to_one_biology(target_campaign):
    config = target_campaign()
    path, ctx = files(config)
    data = json.loads(ctx.read_text())
    positions = [21,22,23,24,21,22,23,24]
    data['target']['canonical_positions_by_chain'] = {'A':positions}
    ctx.write_text(json.dumps(data))
    write_rows(path, [{**row,'uniprot_position':str(p)} for row,p in zip(read_rows(path),positions)])
    assert [r['canonical'] for r in profile(config)['residue_mapping']] == positions


def test_heteromer_has_per_chain_numbering(target_campaign):
    config = target_campaign()
    path, ctx = files(config)
    pdb = config.parent / 'target.pdb'
    a = pdb.read_text().split('END')[0]
    b = a.replace(' ALA A', ' GLY B')
    pdb.write_text(a + b + 'END\n')
    constraint_path = config.parent / 'target.json'
    constraint = json.loads(constraint_path.read_text())
    constraint['chain_ids'] = ['A', 'B']
    constraint_path.write_text(json.dumps(constraint))
    data = json.loads(ctx.read_text())
    data['target'].update(chain_ids=['A','B'], chain_sequences=[
        {'chain_id': c, 'sequence': s, 'sequence_sha256': hashlib.sha256(s.encode()).hexdigest()}
        for c, s in [('A','A'*8), ('B','G'*8)]], reference_chain='A',
        canonical_positions_by_chain={'A':list(range(21,29)), 'B':list(range(101,109))})
    ctx.write_text(json.dumps(data))
    rows = read_rows(path)
    write_rows(path, rows + [{**r, 'chain':'B', 'canonical_aa':'G', 'uniprot_position':str(101+i)}
                             for i, r in enumerate(rows)])
    result = profile(config)
    assert [r['canonical'] for r in result['residue_mapping'] if r['pdb'][0]=='B'] == list(range(101,109))
    del data['target']['canonical_positions_by_chain']
    ctx.write_text(json.dumps(data))
    with pytest.raises(ce.PrepareError, match='Heterogeneous target numbering'):
        profile(config)


def test_omitted_generic_goals_use_su_only_at_prepare_and_role_boundary(target_campaign, monkeypatch):
    config = target_campaign()
    _, ctx = files(config)
    data = json.loads(ctx.read_text())
    del data['objectives']['secondary_goals']
    ctx.write_text(json.dumps(data))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256', hashlib.sha256(ctx.read_bytes()).hexdigest())
    with pytest.raises(ce.PrepareError, match="secondary_goals"):
        ce.load_definition(config)
    from trex import campaign_contract
    assert campaign_contract.specification()['campaign_goal']['secondary_goals'] == []
    # Omission does not invent a target-specific endpoint.
    from trex.campaign_objective import secondary_goals
    assert secondary_goals(data) is None


@pytest.mark.parametrize('goal_ids', [[], ['human_affinity', 'activation']])
def test_focus_uses_declared_goals_and_no_unselected_ph_blocker(target_campaign, goal_ids):
    from types import SimpleNamespace
    from trex import campaign_contract
    from trex.execution.campaign_runtime import decision_focus
    from trex.decision_context import core_view
    goals = [dict(id=g, description=g) for g in goal_ids]
    target_campaign(goals=goals)
    context = {'profile':'structural_campaign', 'goal':campaign_contract.specification()['campaign_goal'],
        'detail_refs':[], 'evaluation_state':{'batches':{}, 'barrier':{'blocks_planning':False},
            'total_gpu_h':48, 'spent_gpu_h':1, 'reserved_gpu_h':2},
        'parent_supply':{'lane_status':'unavailable','lane_reasons':['not selected']},
        'capabilities':{'f':{'executable':True}}}
    adapter = SimpleNamespace(config={'evaluation_tranche_size':8,'canonical_evaluation_attempt_cap_s':180})
    focus = decision_focus(adapter, SimpleNamespace(target_id='TARGET_A'), context, scan=False)
    assert focus['portfolio']['unresolved'] == goal_ids
    assert focus['portfolio']['experimental_endpoints'] == 'unmeasured'
    assert not focus['bottlenecks']
    assert focus['resources']['remaining_unreserved_GPU_h'] == 45
    context['decision_focus'] = focus
    for supervisor in (False, True):
        core = core_view(context, supervisor=supervisor)
        assert core['goal']['secondary_goals'] == goals
        assert 'mouse_binding' not in json.dumps(core)
    # Authored availability alone does not activate an unrelated goal tool.
    adapter.config['proton'] = {'profile':'fixture_selected'}
    assert not decision_focus(adapter, SimpleNamespace(), context, scan=False)['bottlenecks']
    context['goal'] = {**context['goal'], 'secondary_goals': [{'id': 'condition',
        'description': 'Compare the configured conditions.', 'tools': ['proton_pottsmpnn_redesign']}]}
    context['capabilities']['proton_pottsmpnn_redesign'] = {'executable': False}
    assert 'pH redesign lane' in decision_focus(adapter, SimpleNamespace(), context, scan=False)['bottlenecks'][0]


def test_target_frame_mapping_bytes_preserved(target_campaign):
    config = target_campaign()
    definition = ce.load_definition(config)
    target_frame_campaign = replace(definition.campaign,
        execution=replace(definition.campaign.execution, campaign_goal_profile='target_frame_campaign'))
    result = ce.build_target_profile(replace(definition, campaign=target_frame_campaign))
    assert all(row['mature'] == row['canonical'] for row in result['residue_mapping'])
