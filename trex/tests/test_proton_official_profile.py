from copy import deepcopy

import pytest

from trex.proton.contracts import canonical_edit_receipt, family_centers, independent_campaign_contract, select_execution
from trex.proton.profiles import (FROZEN_SHA256, by_sha256, configured_families, official_profile,
    plan_profile, profile, profile_digest, profile_from_config, profile_sha256, request_fields, tokens)


def test_pinned_example_settings_and_legacy_hashes():
    value=official_profile('low_pH_ON')
    assert value['criteria']==dict(method='block_descent',backend='potts',temperature=.05,
        samples_per_site=2,block_size=3,combined_lambda=.3,seed_source='native',
        center_types=['HIS-P','ASP-P','GLU-P'],
        dep_map={'HIS-P':['HIS-S'],'ASP-P':['ASP-D'],'GLU-P':['GLU-D']},
        forbidden_tokens=['HIS-A','ASP-A','GLU-A','UNK'],placement_by='scan_potts',placement_region=['all'],
        repetitive_window_parents=['ARG','LYS','HIS','ASP','GLU'],repetitive_window_radius=2,
        repetitive_window_weight=1.,neighbour_k=16,max_mutations=20,record_trajectory=True)
    for name,sha in FROZEN_SHA256.items():
        assert profile_digest(profile(name))==sha
    assert profile_sha256(value['profile_id'])==profile_digest(value)
    assert by_sha256(profile_digest(value))==value


def test_reverse_direction_only_changes_token_preferences():
    on=official_profile('low_pH_ON');off=official_profile('low_pH_OFF')
    for k in on['criteria'].keys()-{'center_types','dep_map'}:
        assert on['criteria'][k]==off['criteria'][k]
    assert off['criteria']['dep_map']=={'HIS-S':['HIS-P'],'ASP-D':['ASP-P'],'GLU-D':['GLU-P']}


def test_native_overrides_and_repeated_centers_are_content_bound():
    value=official_profile('low_pH_OFF',{'max_mutations':0,'block_max_rounds':23,'placement_region':['surface']},
                           [['H','H','D'],['H','D','E']])
    assert configured_families(value)==('H+H+D','H+D+E')
    assert family_centers('H+H+D')==('H','H','D')
    assert [t['target'] for t in tokens(value,'H+H+D')]==['HIS-S','HIS-S','ASP-D']
    config={'solver_profile':value,'solver_profile_id':value['profile_id'],'solver_profile_sha256':profile_digest(value)}
    assert profile_from_config(config)==value
    assert by_sha256(profile_digest(value),value)==value
    tampered=deepcopy(config);tampered['solver_profile']['criteria']['max_mutations']=20
    with pytest.raises(ValueError,match='resolved settings'):
        profile_from_config(tampered)
    changed=official_profile('low_pH_OFF',{'max_mutations':40})
    with pytest.raises(ValueError,match='digest'):
        by_sha256(profile_digest(value),changed)


@pytest.mark.parametrize('params',[{'max_mutations':-1},{'max_mutations':True},{'temperature':float('nan')},
    {'combined_lambda':1.1},{'samples_per_site':0},{'samples_per_site':2**31+1},
    {'placement_region':['missing']},{'sweep_order':[]},{'hidden_gate':3}])
def test_invalid_native_settings_fail_at_authoring(params):
    with pytest.raises(ValueError):
        official_profile('low_pH_ON',params)


def test_exact_output_defaults_and_selected_parameters_survive_rebinding():
    value=official_profile('low_pH_OFF',{'samples_per_site':3,'combined_lambda':.6})
    authority={'request':request_fields(value,['B'])}
    selected=select_execution(authority,{})
    assert selected['request']['conditions']=={'schema':'trex.proton-conditions.v1','lambda':.6,'solver_seed_start':0,'count':3}
    selected=select_execution(selected,{'max_outputs':17,'solver_seed':4,'combined_lambda':.2})
    assert select_execution(selected,{})==selected
    assert select_execution(selected,{'max_outputs':1})['request']['conditions']['count']==1
    contract={'native_parameters':{'max_outputs':{'minimum':1,'maximum':2**31}},
              'output_bound_semantics':{'kind':'qualified_exact_parameter_bound','parameter':'max_outputs','default':1}}
    assert independent_campaign_contract(contract,profile=value)['output_bound_semantics']['default']==3


def test_native_designable_cap_does_not_impose_total_canonical_twenty():
    parent='A'*24;child='HDE'+'V'*21
    receipt=canonical_edit_receipt(parent,child,{0:'H',1:'D',2:'E'},list(range(3,24)),cap=None)
    assert receipt['canonical_edit_count']==24 and receipt['canonical_edit_cap'] is None
    assert not receipt['canonical_edit_cap_exceeded']
    assert canonical_edit_receipt(parent,child,{0:'H',1:'D',2:'E'},list(range(3,24)),cap=20)['canonical_edit_cap_exceeded']
    with pytest.raises(ValueError,match='mask'):
        canonical_edit_receipt(parent,child,{0:'H',1:'D',2:'E'},list(range(3,23)),cap=None)


def test_repeated_center_plan_preserves_every_scan_and_distinct_position():
    from trex.proton.plans import build_plan,choose_sites,center_map
    value=official_profile('low_pH_ON',center_compositions=[['H','H','D']])
    scan=[{'binder_position':i,'placement_gap':float(i)} for i in range(4)]
    scans=[scan,scan,scan];sites=choose_sites(scans)
    plan=build_plan(value,family='H+H+D',context={'encoded_context_id':'context'},potts_table_hash='tables',
        scans=scans,sites=sites,pins=[],designable_context=[3],designable_binder=[3],cap=None,
        allowed=[1],pinned_assignment=[1]*4,normalization={},criteria_template={},target_chains=['B'])
    assert center_map(plan)=={0:'H',1:'H',2:'D'}
    assert [s['center_ordinal'] for s in plan['placement_scan']]==[0,1,2]
    assert plan_profile(plan)==value
    assert 'arms' not in plan
    from trex.proton.contracts import request_arms
    assert len(request_arms({'mode':'prepare_centers',**request_fields(value,['B'])}))==2



def test_his_display_order_keeps_repeated_centers_and_unknown_labels_safe():
    from trex.proton.contracts import his_first
    assert sorted(['X', 'D+D', 'D+E', 'H+H+D', 'H'], key=his_first)==['H', 'H+H+D', 'D+E', 'D+D', 'X']
    assert his_first('X') > his_first('D+D')
    with pytest.raises(ValueError, match='center composition'):
        family_centers('X')
    with pytest.raises(ValueError, match='center composition'):
        official_profile('low_pH_ON', center_compositions=[['X']])
