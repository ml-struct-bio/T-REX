"""Target substitution keeps the modern campaign; no native/provider execution."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import yaml

from trex.campaign_profiles import STRUCTURAL_GOAL_PROFILE as GOAL, STRUCTURAL_BINDER_PROFILE as L

from trex.tests.fixtures.target_neutral_campaign import ROOT, target_campaign  # noqa: F401


def test_two_targets_use_same_loader_without_target_registration(target_campaign):
    from trex.campaign_entry import load_definition,check_target,build_target_profile
    from trex.methods.resolve import CampaignMethods
    profiles=[]
    for name in ['NEW_RECEPTOR','UNREGISTERED_ENZYME']:
        d=load_definition(target_campaign(name))
        checked=check_target(d)
        p=build_target_profile(d)
        assert p['target_id']==name and p['target_chains']==['A']
        assert checked['hotspots_sequence']
        assert d.template['observations']=={L:{'kind':'af2_refold','lane':'core'}}
        assert d.template['proton']=={}
        assert d.template['tranche_controller']['evaluation_tranche_size']==1
        assert set(d.methods)=={'complexa_beam'}
        profiles.append(p)
    assert profiles[0]['target_id']!=profiles[1]['target_id']
    assert profiles[0]['structure_sha256'] != profiles[1]['structure_sha256']
    assert profiles[0]['sequence_sha256'] != profiles[1]['sequence_sha256']


@pytest.mark.parametrize('role',['planner','supervisor'])
@pytest.mark.parametrize('goals',[[],[dict(id='activation',description='Functional activation')]])
def test_roles_keep_common_objective_and_explicit_optional_goals(target_campaign,role,goals):
    from trex import campaign_contract
    target_campaign(goals=goals)
    spec=campaign_contract.specification()
    assert spec['campaign_goal']['secondary_goals']==goals
    text=campaign_contract.system_prompt(role,campaign_context={'evaluation_state':{'evaluation_tranche_size':8}})
    pass
    assert 'canonical_af2_structural_target_aligned' in text
    assert 'whole-trimer' not in text and 'C3' not in text
    assert 'up to 8' in text and 'SU-only' in text
    assert spec['campaign_goal']['experimental_endpoints'] == 'unmeasured'


def test_binder_alignment_without_trimer_and_legacy_frame_preserved():
    from trex.tests.fixtures.af2_observation_target_frame_rmsd import _arrays
    from trex.af2_observation import recompute
    rng=np.random.default_rng(1)
    reference=rng.normal(size=(17,3));prediction=reference.copy();prediction[8:]+=[20,0,0]
    a=_arrays(reference,prediction,8)
    new=recompute(a,L);old=recompute(a,'canonical_af2_target_aligned')
    assert new['binder_scrmsd_ca']==pytest.approx(0,abs=1e-8)
    assert old['binder_scrmsd_ca']==pytest.approx(20)
    assert new['plddt']==old['plddt'] and new['i_pae']==old['i_pae']


def test_current_reasoning_and_lookup_recovery_are_not_target_named(monkeypatch):
    from trex.decision_rule_profiles import a5x_decision_rules
    from trex.llm.lookup_dialogue import _recovering
    from trex.llm.context_packing import _modern
    from trex.llm.context_limits import context_limits
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE',GOAL)
    assert a5x_decision_rules() and _recovering()
    assert _modern({'task_context':{'profile':GOAL}})
    assert context_limits(GOAL)['max_request_bytes']==context_limits('structural_campaign')['max_request_bytes']


def test_historical_profile_cannot_be_silently_relabelled(target_campaign):
    from trex.campaign_entry import load_definition
    path=target_campaign();cfg=yaml.safe_load(path.read_text())
    cfg['execution']['canonical_observation_profile']='canonical_af2_target_aligned'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='profiles differ'):
        load_definition(path)


def test_prepared_external_target_inputs_are_hash_bound(target_campaign,tmp_path):
    from trex import campaign_entry as ce
    from trex.campaign.definition_resolution import launch_values
    from trex.tests.fixtures.campaign_definition_resolution import args
    d=ce.load_definition(target_campaign())
    run=tmp_path/'run';run.mkdir()
    launch=ce.parse_launch(**launch_values(d,args())[0])
    (run/ce.FILES['target_constraint']).write_text(d.constraint_path.read_text())
    path=ce.write_run_campaign(d,run,source_root=ROOT,launch=launch,
        families=['complexa_beam','structure_refilter'],claude_binary='/opt/claude')
    raw=yaml.safe_load(path.read_text())
    assert Path(raw['memory']['target_context_path']).parent==run
    assert Path(raw['target']['residue_map']).parent==run
    manifest={'files':{key:ce._ref(run/ce.FILES[key]) for key in ('campaign','target_context','target_residue_map')}}
    assert ce._manifest_files_unchanged(run,manifest)==[]
    (run/ce.FILES['target_context']).write_text('{}')
    assert ce._manifest_files_unchanged(run,manifest)
    ce.write_launch_scripts(run,launch,python='/opt/python',foldseek=None,dry_run=True,target_neutral=True)
    assert not (run/'post_export.sh').exists()
    assert 'trex-frame' not in (run/ce.FILES['launch']).read_text()


def test_method_metadata_sources_and_missing_context_not_inferred(target_campaign):
    from trex.structural_campaign import method_context
    from trex.campaign_profiles import modern_reasoning
    target_campaign()
    assert modern_reasoning() and not modern_reasoning(None)
    context=method_context()
    sources={s['source_id'] for s in context['sources']}
    for card in context['cards']:
        assert set(card.get('source_refs',[])) <= sources
        assert 'full-ECD' not in card.get('inputs','')


from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: E402,F401


def test_neutral_archive_projects_history_and_both_role_inputs(campaign,target_campaign,monkeypatch):
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    from trex import planner,supervisor,campaign_contract
    from trex.decision_context import prompt_view
    from trex.identity import digest
    from trex.schemas import ResultRecord
    adapter,evidence=campaign
    target_campaign(adapter.target.target_id)
    ctx=runtime.project(adapter,evidence,classified_results=list(adapter.archive.iter_records(ResultRecord)),spawning_actions={})
    assert ctx['profile']==GOAL
    assert ctx['input_rows'] and ctx['parent_history_coverage']
    runtime.load_snapshot(adapter,ctx['snapshot_id'])
    ctx['context_efficiency_profile']='shared_evidence'
    ctx['context_sha256']=digest({k:v for k,v in ctx.items() if k!='context_sha256'})
    view=prompt_view(ctx)
    assert 'C3' not in view['input_row_coverage']['row_legend']['geometry_bins']
    assert view['goal']['secondary_goals']==[]
    ev=replace(evidence,task_context=ctx)
    # Actual role builders exercise shared static metadata and modern task context.
    from trex.llm.context_packing import pack_request
    for role,body in (('planner',planner.build_user_prompt(ev,[],[])),('supervisor',supervisor.build_user_prompt(ev,[],[]))):
        pass
        assert (GOAL) in body and adapter.target.target_id in body
        packed=pack_request(json.loads(body),campaign_contract.system_prompt(role))
        assert json.loads(packed['validation_payload'])['task_context']['profile']==(GOAL)
        assert 'C3' not in packed['system']


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),0,-1])
def test_invalid_common_limits_rejected(bad):
    from trex.campaign.structural_definition import CampaignParts,SCHEMA
    with pytest.raises(ValueError,match='limits'):
        CampaignParts.parse({'schema':SCHEMA,'common':{'canonical_evaluation_attempt_cap_s':bad,'evaluator_outage_consecutive_failures':2}})


@pytest.fixture
def neutral_report(tmp_path):
    from trex.af2_observation import save_observation,recompute,file_sha256,json_sha256
    from trex.af2_protocol import refilter_protocol,protocol_hash
    from trex.tests.fixtures.af2_observation_target_frame_rmsd import _arrays
    ref=np.round(np.random.default_rng(9).normal(size=(17,3)),3)
    pred=ref.copy();pred[8:]+=[0,0,20]
    a=_arrays(ref,pred,8);a['plddt_0_1'][:]=.95;a['pae_A'][:]=6
    def write(path,coords):
        lines=[]
        for i,xyz in enumerate(coords):
            chain,pos,name=('A',i+1,'ALA') if i<8 else ('B',i-7,'TRP')
            lines.append(f'ATOM  {i+1:5d}  CA  {name:3s} {chain}{pos:4d}    '
                         f'{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 95.00           C')
        path.write_text('\n'.join(lines)+'\nEND\n')
    source=tmp_path/'input.pdb';prediction=tmp_path/'prediction.pdb'
    write(source,ref);write(prediction,pred)
    r37=np.zeros((17,37,3));r37[:,1]=ref
    p37=np.zeros((17,37,3));p37[:,1]=pred
    mask=np.zeros((17,37));mask[:,1]=1
    native=recompute(a,'canonical_af2_target_aligned')
    audit=save_observation(aux=dict(plddt=a['plddt_0_1'],pae=a['pae_A'],atom_positions=p37,i_ptm=.81),
        inputs=dict(seq_mask=a['seq_mask'],batch=dict(all_atom_positions=r37,all_atom_mask=mask)),
        target_length=8,input_pdb=source,reference_pdb=source,target_chains='A',binder_chain='B',
        out_dir=tmp_path,native_metrics=native,prediction_frame='native_target_aligned',observation_profile=L)
    protocol=refilter_protocol('af2_refold',model_names=['model_1_multimer_v3'],num_recycles=3,use_initial_guess=True)
    identity=dict(input_sha256=file_sha256(source),seed=0,target_chain='A',binder_chain='B',
        observation_profile=L,metric_reference_sha256=file_sha256(source))
    provenance=dict(weights={'fixture':'synthetic'},runner_files={'fixture':'synthetic'})
    report=dict(input_pdb=str(source),target_chain='A',binder_chain='B',metric_audit=audit,
        observation_profile=L,native_metrics=native,metrics=dict(audit['metrics'],iptm=.81,
        predicted_pdb=str(prediction),model_names=['model_1_multimer_v3']),execution_input=identity,
        scoring_protocol=protocol,scoring_protocol_sha256=protocol_hash(protocol),prediction_sha256=file_sha256(prediction),
        evaluator_provenance=provenance,evaluator_provenance_sha256=json_sha256(provenance))
    (tmp_path/'af2_expected_protocol.json').write_text(json.dumps(protocol))
    (tmp_path/'af2_expected_input.json').write_text(json.dumps(identity))
    return report


def test_neutral_observation_roundtrip_and_primary_credit(neutral_report,tmp_path,monkeypatch):
    from dataclasses import replace
    from trex.af2_observation import verify_observation
    from trex.tests.fixtures.target_frame_canonical_observation import parse_saved
    from trex.evidence.attribution import is_canonical_su_record
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE',L)
    assert verify_observation(neutral_report,tmp_path)['binder_scrmsd_ca'] < .001
    row=parse_saved(tmp_path,neutral_report)
    assert row.bins['evaluation_status']=='complete' and row.bins['canonical_evaluation_class']=='strict'
    assert float(row.bins['af2_target_aligned_binder_rmsd_A'])==pytest.approx(20)
    assert not is_canonical_su_record(row)
    assert is_canonical_su_record(replace(row,bins={**row.bins,'canonical_primary':'true'}))


@pytest.mark.parametrize('change',['profile','axis','pose','metric','input'])
def test_neutral_observation_tamper_rejected(neutral_report,tmp_path,change):
    from trex.af2_observation import verify_observation
    from trex.tests.fixtures.target_frame_canonical_observation import parse_saved
    from trex.success_criteria import is_strict_success
    r=neutral_report
    if change=='profile': r['observation_profile']='canonical_af2_target_aligned'
    if change=='axis': r['metric_audit']['rmsd_definition']='target_aligned_binder_CA_RMSD_A'
    if change=='pose': r['metric_audit']['pose_diagnostics']['target_aligned_binder_rmsd_A']=0.
    if change=='metric': r['metrics']['binder_scrmsd_ca']=.8
    if change=='input': r['execution_input']['input_sha256']='0'*64
    if change != 'input':  # execution identity is checked by the parser, raw arrays by verify_observation
        with pytest.raises(ValueError): verify_observation(r,tmp_path)
    assert not is_strict_success(parse_saved(tmp_path,r).metrics)


def test_generic_rows_do_not_inherit_ph_parent_thresholds(monkeypatch):
    from trex.decision_context import compact_row
    from trex.identity import RecordRef
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE',GOAL)
    row={'ref':RecordRef('00000000-0000-0000-0000-000000000001','result','r','0'*64).to_dict(),
         'metrics':{'pLDDT':95,'iptm':.9,'binder_scRMSD':.5},
         'structural_progress':{'status':'strict'}}
    assert 'ph_tier_axis_gaps' not in compact_row(row,'fixture')


def test_optional_observation_cannot_claim_canonical_authority(target_campaign,tmp_path):
    from trex.campaign_entry import load_definition
    from trex.campaign.structural_definition import SCHEMA
    path=target_campaign();cfg=yaml.safe_load(path.read_text())
    template=tmp_path/'optional.json'
    template.write_text(json.dumps({'schema':SCHEMA,'common':{'canonical_evaluation_attempt_cap_s':180,'evaluator_outage_consecutive_failures':2},
        'optional':{'observations':{'mouse_af2_refold':{'kind':'af2_refold','lane':'core'}}}}))
    cfg['execution']['tranche_config_path']=str(template);path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='optional observation'):load_definition(path)
