"""Goal-scoped real projection/packing with synthetic providers, CPU only."""
from trex.tests.fixtures.goal_patch import patch_configured
import json,re,hashlib
from pathlib import Path
import pytest
from trex import campaign_contract,target_context,target_diagnostics
from trex.campaign import variants
from trex.campaign_entry import load_definition
from trex.observations import protocols
from types import SimpleNamespace
import yaml
from trex.campaign_objective import selected_goal_features,diagnostic_groups
from trex.llm import context_packing as packing
from trex.tests.fixtures.campaign_control import campaign,bridge
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.goal_campaign import _case,_run_both
SETUPS=[('su',[],[]),('other',[{'id':'activation','description':'Improve receptor activation.'}],[]),('ph',[{'id':'condition','description':'Compare the declared conditions.'}],['ph_geometry']),('mouse',[{'id':'ortholog','description':'Compare the declared constructs.'}],['mouse_conservation']),('both',[{'id':'conditions','description':'Compare declared conditions and constructs.'}],['ph_geometry','mouse_conservation'])]
BAD_PH=re.compile(r'\bProton\b|\bPotts\b|\bpH\b|proton_pottsmpnn|ph_tau|PH_admissible|ph_tiers|proton_plans|paired_proton_groups')
BAD_MOUSE=re.compile(r'\bmouse\b|human_mouse|mouse_refold|mouse_conservation')

@pytest.mark.parametrize('name,goals,groups',SETUPS,ids=[x[0] for x in SETUPS])
def test_full_packed_role_scope(campaign,target_campaign,monkeypatch,name,goals,groups):
 adapter,_,_,_,_,_=_case(campaign,target_campaign,monkeypatch,'su-only-disabled' if not goals else 'goals-enabled')
 path=Path(__import__('os').environ['TREX_TARGET_CONTEXT']);data=json.loads(path.read_text())
 data['objectives']['secondary_goals']=goals;data['diagnostics']={'enabled_groups':groups}
 data['claims']=[{'id':'common','scope':'reference','text':'Common target background.'},
    {'id':'condition_prior','scope':'hypothesis','goal_ids':['condition','conditions'],'text':'pH-specific background.'},
    {'id':'ortholog_prior','scope':'hypothesis','goal_ids':['ortholog','conditions'],'text':'mouse-specific background.'}]
 path.write_text(json.dumps(data));monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
 for item in _run_both(adapter,monkeypatch):
  system=campaign_contract.system_prompt(item['role'],campaign_context=item['context'])
  packed=packing.pack_request(item['body'],system,role=item['role'],max_bytes=270000)
  payload=json.loads(packed['validation_payload']);wire=packed['system']+packed['validation_payload']
  leaks=[]
  if 'ph_geometry' not in groups:leaks += [m.group() for m in BAD_PH.finditer(wire)]
  if 'mouse_conservation' not in groups:leaks += [m.group() for m in BAD_MOUSE.finditer(wire)]
  assert not leaks, sorted(set(leaks))
  assert 'objective_diagnostics' not in payload['evidence'] and 'target_diagnostics' not in payload['evidence']
  assert ('goal_diagnostics' in wire)==bool(groups)
  assert 'proton_plans' not in payload['task_context']
  assert all('proton' not in k for k in payload['task_context'].get('methods',{}))
  assert payload['task_context']['goal']['secondary_goals']==goals
  assert 'pLDDT' in wire and 'binder_scRMSD' in wire


def test_explicit_bindings_never_goal_name_inference(monkeypatch):
 data={'objectives':{'secondary_goals':[]},'diagnostics':{'enabled_groups':['ph_geometry','mouse_conservation']}}
 monkeypatch.setattr(target_context,'active_context',lambda target_id=None:(data,'a'*64))
 assert diagnostic_groups(data)==set() and selected_goal_features()==set()
 data['objectives']['secondary_goals']=[{'id':'unrelated','description':'pH and mouse appear here but select no feature.'}]
 data['diagnostics']['enabled_groups']=[]
 assert selected_goal_features()==set()
 data['objectives']['secondary_goals'][0]['tools']=['proton_pottsmpnn_redesign']
 assert selected_goal_features()=={'proton','ph'}
 data['objectives']['secondary_goals'][0]['tools']=['mouse_af2_refold']
 assert selected_goal_features()=={'mouse'}


def test_su_only_annotation_and_observation_do_no_optional_work(monkeypatch):
 from types import SimpleNamespace
 data={'objectives':{'secondary_goals':[]},'diagnostics':{'enabled_groups':['ph_geometry']}}
 monkeypatch.setattr(target_diagnostics,'active_context',lambda target_id=None:(data,'a'*64))
 def fail(*a,**k):pytest.fail('Inactive optional diagnostics ran')
 monkeypatch.setattr(target_diagnostics,'assess_record',fail)
 row=SimpleNamespace(target_id='T',exit_status='ok',artifacts={'pdb_path':'/not-read.pdb','target_diagnostics':'/not-read.json'})
 assert target_diagnostics.annotate_record(row,Path('/not-written')) is row
 monkeypatch.setattr(target_diagnostics,'read_report',fail)
 assert target_diagnostics.observation(row,{}) is None


@pytest.mark.parametrize('profile', ['structural_campaign', 'target_frame_campaign'])
def test_every_profile_scopes_optional_goal_instructions(monkeypatch,profile):
 monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE',profile)
 data={'objectives':{'allocation':{'profile':'su_per_worker_gpu_hour'},'secondary_goals':[]},'diagnostics':{'enabled_groups':[]}}
 monkeypatch.setattr(target_context,'active_context',lambda target_id=None:(data,'a'*64))
 for name,goals,groups in SETUPS:
  data['objectives']['secondary_goals']=goals;data['diagnostics']['enabled_groups']=groups
  context={'goal':{'secondary_goals':goals},'methods':{},'observation_protocols':{}}
  for role in ['planner','supervisor']:
   system=campaign_contract.system_prompt(role,campaign_context=context)
   if 'ph_geometry' not in groups:assert not BAD_PH.search(system)
   if 'mouse_conservation' not in groups:assert not BAD_MOUSE.search(system)
   if 'ph_geometry' in groups:assert 'declared conditions' in system
   if 'mouse_conservation' in groups:assert 'configured construct' in system


def test_authored_common_and_goal_background_is_selected_without_source_mutation(monkeypatch):
 from copy import deepcopy
 monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
 root=Path(__file__).resolve().parents[2]
 for site in ['cd45']:
  original=json.loads((root/'examples/publication_campaign/target.context.json').read_text())
  # The CD45 example has one common claim; these two are scoped to the goals selected below.
  original['claims']+=[{'id':'ph_reference','scope':'model_scope','goal_ids':['ph_selectivity'],
                        'text':'The pH 7.4 and pH 6.0 assay states are unmeasured for campaign designs.'},
                       {'id':'mouse_reference','scope':'model_scope','goal_ids':['mouse_cross_reactivity'],
                        'text':'The mouse ortholog construct is unmeasured for campaign designs.'}]
  for ids in [[],['ph_selectivity'],['mouse_cross_reactivity'],['unrelated']]:
   data=deepcopy(original);data['objectives']['allocation']={'profile':'su_per_worker_gpu_hour'}
   data['objectives']['secondary_goals']=[{'id':g,'description':'An explicitly selected endpoint.'} for g in ids]
   before=deepcopy(data);view=target_context.prompt_view(data,'a'*64)
   assert data==before
   assert all(not c.get('goal_ids') or set(ids).intersection(c['goal_ids']) for c in view['claims'])
   if not ids or ids==['unrelated']:
    assert not BAD_PH.search(json.dumps(view)) and not BAD_MOUSE.search(json.dumps(view))
   assert any(c['id']=='cd45_construct' and '88-residue' in c['text'] for c in view['claims'])


def test_endpoint_specific_protocols_are_off_without_selected_goals(monkeypatch):
 from types import SimpleNamespace
 from trex.observations import protocols
 from trex import campaign_objective
 configured={'predict':{'kind':'complex_prediction'},
    'ortholog':{'kind':'mouse_refold'},'linkage':{'kind':'energy_decomposition'},
    'protenix_target_comparison':{'kind':'complex_prediction'}}
 source=SimpleNamespace(target=SimpleNamespace(target_id='T'),config={'campaign':{'observation_protocols':configured}})
 goal={'secondary_goals':[]}
 patch_configured(monkeypatch, lambda target_id=None:goal)
 assert set(protocols.configured(source))=={'predict'}
 goal['secondary_goals']=[{'id':'other','description':'An unrelated endpoint.','tools':[]}]
 assert set(protocols.configured(source))=={'predict'}
 goal['secondary_goals'][0]['tools']=['protenix_target_comparison']
 assert set(protocols.configured(source))=={'predict','protenix_target_comparison'}
 assert configured==source.config['campaign']['observation_protocols']


@pytest.mark.parametrize('with_reference',[True,False],ids=['valid-reference','no-reference'])
@pytest.mark.parametrize('tools',[None,[]],ids=['omitted','explicit-empty'])
def test_custom_structural_goal_does_not_inherit_endpoint_specific_observation(target_campaign,tmp_path,monkeypatch,tools,with_reference):
 base=target_campaign('BOUNDARY_TARGET');raw=yaml.safe_load(base.read_text())
 mouse=base.parent/'ortholog.pdb';mouse.write_text((base.parent/'target.pdb').read_text().replace(' A ',' X '))
 pairs=base.parent/'pairs.json';pairs.write_text(json.dumps([[f'A{i}',f'X{i}'] for i in range(1,9)]))
 if with_reference:raw['target']['mouse']={'pdb':str(mouse),'correspondence':str(pairs),'chain_map':{'A':'X'},'scope':'declared-ortholog','max_superposition_rmsd_A':.5,'endpoint_pH':7.4}
 template=json.loads(Path(raw['execution']['tranche_config_path']).read_text())
 template.setdefault('optional',{}).setdefault('observations',{})['mouse_af2_refold']={'kind':'mouse_refold','lane':'optional','provider':'trex.observations.backends:af2_observation'}
 template['optional']['observations']['protenix_complex_prediction']={'kind':'complex_prediction','lane':'optional'}
 template_path=base.parent/'catalog.json';template_path.write_text(json.dumps(template));raw['execution']['tranche_config_path']=str(template_path);base.write_text(yaml.safe_dump(raw))
 goal={'id':'activation','description':'Compare receptor activation.'}
 if tools is not None:goal['tools']=tools
 derived=variants.derive(base,tmp_path/'derived',goals=[goal],optimizers=[])
 definition=load_definition(derived);context=definition.context_path
 monkeypatch.setenv('TREX_TARGET_CONTEXT',str(context));monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',hashlib.sha256(context.read_bytes()).hexdigest())
 configured=protocols.configured(SimpleNamespace(target=SimpleNamespace(target_id='BOUNDARY_TARGET'),config={'campaign':{'observation_protocols':definition.template['observations']}}))
 assert 'mouse_af2_refold' not in definition.template['resolved_parts']['optional']['observations']
 assert 'protenix_complex_prediction' in configured
 assert not any(p['kind']=='mouse_refold' for p in configured.values()), {'goals':[goal],'available':sorted(configured)}
