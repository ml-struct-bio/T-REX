"""One-edit campaign settings through real prepare writers on the CD45 example; provider/GPU mocked."""
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import pytest
import yaml

from trex import campaign_entry as ce
from trex.campaign.definition_resolution import resolve_template, launch_values
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE as L
from trex.tests.fixtures.cd45_example import copy_example
from trex.tests.fixtures.campaign_entry_prepare_and_approve import prepared_fixture

from trex.tests.fixtures.campaign_definition_resolution import ROOT, changed, args  # noqa: F401


#: The README's optional cross-model observation, added to a copied ``common.template.json``.
OPTIONAL_ESMFOLD2 = {'esmfold2_complex_prediction': {'kind': 'complex_prediction', 'lane': 'optional'}}


@pytest.mark.parametrize('hours',[48,12])
def test_one_wall_edit_reaches_budget_scheduler_and_campaign(tmp_path,hours):
    definition=changed(tmp_path,hours=hours)
    values,origins=launch_values(definition,args())
    launch=ce.parse_launch(**values)
    assert launch.max_wall_h==hours and launch.worker_budget_gpu_h==4*hours
    run=tmp_path/'run'; run.mkdir()
    campaign=ce.write_run_campaign(definition,run,source_root=ROOT,launch=launch,
        families=['complexa_beam','structure_refilter'],claude_binary='/opt/claude')
    assert yaml.safe_load(campaign.read_text())['run']['max_wall_hours']==hours
    assert any(ce._slurm_time(hours) in x for x in ce._sbatch_header(run,launch,name='test',hours=launch.max_wall_h,log='log'))
    assert origins['max_wall_h']=='campaign.run.max_wall_hours'


def test_explicit_override_and_worker_count_propagate(tmp_path):
    definition=changed(tmp_path)
    cli=args(); cli.max_wall_h=12; cli.worker_gpus='0,1'
    values,origins=launch_values(definition,cli)
    assert ce.parse_launch(**values).worker_budget_gpu_h==24
    assert origins['max_wall_h']=='cli'
    cli.worker_budget_gpu_h=25
    with pytest.raises(ce.PrepareError,match='exceeds'): ce.parse_launch(**launch_values(definition,cli)[0])
    cli.worker_budget_gpu_h=10
    assert ce.parse_launch(**launch_values(definition,cli)[0]).worker_budget_gpu_h==10


@pytest.mark.parametrize('profile',[L])
def test_one_metric_profile_edit_reaches_all_template_consumers(tmp_path,profile):
    definition=changed(tmp_path,profile=profile)
    t=definition.template
    assert t['evaluator']['observation_profile']==profile
    assert t['tranche_controller']['observation_profile']==profile
    assert [k for k,v in t['observations'].items() if v['kind']=='af2_refold']==[profile]


def test_one_method_list_is_selection_not_capability_catalog(tmp_path):
    definition=changed(tmp_path,families=['complexa_mcts','structure_refilter'])
    assert set(definition.methods)=={'complexa_mcts'}
    assert 'proteinmpnn_redesign' in definition.template['method_catalog']
    receipt = tmp_path/'unused.json'; receipt.write_text('{}')
    registry = tmp_path/'registry.json'
    registry.write_text(json.dumps({'schema':ce.REGISTRY_SCHEMA,
        'campaign':definition.template['template_id'],
        'target_structure_sha256':definition.template['target']['structure']['sha256'],
        'methods':{'proteinmpnn_redesign':ce._ref(receipt)}}))
    loaded = ce.load_registry(registry,definition)
    assert 'proteinmpnn_redesign' in loaded['methods']
    assert 'proteinmpnn_redesign' not in definition.methods
    from trex.methods.spec import UnknownMethodError
    with pytest.raises(UnknownMethodError,match="unknown method family 'not_a_method'"):
        changed(tmp_path,families=['not_a_method','structure_refilter'])


def test_invalid_binding_rejected_and_current_launch_requires_budget(tmp_path):
    definition=changed(tmp_path)
    # The structural template binds no field; a campaign-bound copy of its resolved form does.
    raw=copy.deepcopy(definition.template)
    raw['llm']={'profile':{'$campaign':'llm.missing'}}
    with pytest.raises(ValueError,match='Unknown campaign binding'): resolve_template(raw,definition.campaign)
    raw['llm']['profile']={'$campaign':'llm.profile','value':'shadow'}
    with pytest.raises(ValueError,match='only a string'): resolve_template(raw,definition.campaign)
    values, _ = launch_values(definition, args())
    values['worker_budget_gpu_h'] = None
    with pytest.raises(ce.PrepareError,match='budget missing'):
        ce.parse_launch(**values)


@pytest.mark.parametrize('owner',['evaluator','tranche_controller'])
def test_stale_literal_profile_cannot_override_campaign(tmp_path,owner):
    definition=changed(tmp_path)
    raw=copy.deepcopy(definition.template)
    raw[owner]['observation_profile']='canonical_af2_target_aligned'
    with pytest.raises(ValueError,match='differs from campaign'):
        resolve_template(raw,definition.campaign)


@pytest.fixture
def definition(tmp_path):
    return changed(tmp_path,hours=12,context=True,optional=OPTIONAL_ESMFOLD2)


@pytest.mark.parametrize('cap', [None, 500])
def test_actual_prepare_freezes_resolved_context_and_launch(prepared_fixture,definition,cap):
    authored = yaml.safe_load(definition.yaml_path.read_text())
    authored['llm']['max_cost_usd'] = cap
    definition.yaml_path.write_text(yaml.safe_dump(authored, sort_keys=False))
    definition = ce.load_definition(definition.yaml_path)
    run_prepare,_,_=prepared_fixture
    code,run=run_prepare('single_config',extra={'campaign':definition.template['template_id']},**{
        '--config':str(definition.yaml_path),'--worker-gpus':None,'--max-wall-h':None,
        '--worker-budget-gpu-h':None,'--seed':None})
    assert code==3  # mock receipts cannot supply real provider/acceptance gates
    manifest=json.loads((run/ce.FILES['manifest']).read_text())
    resolved=json.loads((run/ce.FILES['resolved_definition']).read_text())
    tc=json.loads((run/ce.FILES['controller_config_draft']).read_text())
    assert manifest['launch']['max_wall_h']==12 and tc['total_gpu_h']==48
    assert resolved['launch']==manifest['launch']
    assert tc['observation_profile']==L
    assert tc['evaluation_tranche_size']==1
    # No automatic observations by default; LLM-requested protocols are still selected
    # (here unavailable only because the mock registry holds no observation receipt).
    assert definition.campaign.execution.automatic_observation is None and 'automatic_observation' not in tc
    status = json.loads((run/ce.FILES['observation_protocols']).read_text())['status']
    assert status['esmfold2_complex_prediction']['lane'] == 'optional'
    if cap is None:
        assert 'max_cost_usd' not in tc['campaign']['provider_limits']
    else:
        assert tc['campaign']['provider_limits']['max_cost_usd']==cap
    assert yaml.safe_load((run/'campaign.yaml').read_text())['llm']['max_cost_usd']==cap
    assert resolved['template']['tranche_controller']['evaluation_tranche_size']==1
    assert tc['campaign']['context_profile']=='shared_evidence'
    assert tc['campaign']['output_profile']=='explicit_explanation'
    assert tc['campaign']['reference_profile']=='full_refs'
    assert resolved['template']['tranche_controller']['observation_profile']==tc['observation_profile']
    assert manifest['configuration_resolution']['launch_sources']['max_wall_h']=='campaign.run.max_wall_hours'
    assert ce._manifest_files_unchanged(run,manifest)==[]
    frozen=run/ce.FILES['resolved_definition']
    frozen.write_text(frozen.read_text()+' ')
    assert any(str(frozen) in reason for reason in ce._manifest_files_unchanged(run,manifest))

@pytest.mark.parametrize('size',[4,8,16])
def test_one_tranche_edit_reaches_resolved_template(tmp_path,size):
    definition=changed(tmp_path)
    raw=yaml.safe_load(definition.yaml_path.read_text())
    raw['execution']['evaluation_tranche_size']=size
    definition.yaml_path.write_text(yaml.safe_dump(raw,sort_keys=False))
    resolved=ce.load_definition(definition.yaml_path)
    assert resolved.campaign.execution.evaluation_tranche_size==size
    assert resolved.template['tranche_controller']['evaluation_tranche_size']==size
    template=copy.deepcopy(resolved.template)
    template['tranche_controller']['evaluation_tranche_size']=size+1
    with pytest.raises(ValueError,match='Tranche size differs'):
        resolve_template(template,resolved.campaign)


#: An opted-in automatic-observation policy with a 0.15 GPU-fraction cap.
OPT_IN = {'profile': 'new_su_fast_check', 'protocol_id': 'esmfold2_complex_prediction', 'model': 'esmfold2_fast',
          'seed': 0, 'max_gpu_fraction': .15}


def test_prepare_requires_a_numeric_automatic_observation_cap(prepared_fixture, definition):
    """A campaign that opts in states its automatic-observation cap; null is refused."""
    authored = yaml.safe_load(definition.yaml_path.read_text())
    # Authoring an automatic-observation policy requires an explicit numeric cap.
    authored['execution']['automatic_observation'] = {
        'profile': 'new_su_cross_model_checks', 'max_gpu_fraction': None,
        'observations': [{key: OPT_IN[key] for key in ('protocol_id', 'model', 'seed')}]}
    definition.yaml_path.write_text(yaml.safe_dump(authored, sort_keys=False))
    definition = ce.load_definition(definition.yaml_path)
    run_prepare, _, _ = prepared_fixture
    with pytest.raises(ce.PrepareError, match='max_gpu_fraction must be a number'):
        run_prepare('single_config', extra={'campaign': definition.template['template_id']},
                    **{'--config': str(definition.yaml_path), '--worker-gpus': None, '--max-wall-h': None,
                       '--worker-budget-gpu-h': None, '--seed': None})


def test_opted_in_automatic_observation_is_frozen_with_its_cap(prepared_fixture, definition):
    """The automatic-observation code is an opt-in; an opted-in policy is frozen with its cap."""
    authored = yaml.safe_load(definition.yaml_path.read_text())
    authored['execution']['automatic_observation'] = dict(OPT_IN)
    definition.yaml_path.write_text(yaml.safe_dump(authored, sort_keys=False))
    definition = ce.load_definition(definition.yaml_path)
    run_prepare, _, _ = prepared_fixture
    code, run = run_prepare('single_config', extra={'campaign': definition.template['template_id']},
                             **{'--config': str(definition.yaml_path), '--worker-gpus': None,
                                                        '--max-wall-h': None, '--worker-budget-gpu-h': None, '--seed': None})
    assert code == 3  # mock receipts cannot supply real provider/acceptance gates
    tc = json.loads((run/ce.FILES['controller_config_draft']).read_text())
    assert tc['automatic_observation'] == OPT_IN
    assert tc['automatic_observation']['max_gpu_fraction'] * tc['total_gpu_h'] == pytest.approx(.15 * 48)
