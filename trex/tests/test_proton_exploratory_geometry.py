"""Strict-only exploration under geometry uncertainty: geometry diagnostics never veto or authorize."""
import copy
import json

import pytest

from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.observations import geometry as geom, protocols
from trex.proton.admission import classify_parent
from trex.proton.geometry_admission import EXPLORATORY_POLICY as POLICY, apply_policy, selected_policy

CONFIG = {'observation_profile':'canonical_af2_binder_aligned','proton':{'geometry_admission_policy':POLICY}}
from trex.tests.fixtures.proton_exploratory_geometry import REF, EVAL, admission  # noqa: F401


def receipt(tmp_path, mutate=lambda r:None):
    rules=protocols.geometry_rule_profile('c3_homotrimer_geometry_rules_v1')
    flags={'configured_cleft_engaged':True,'trimer_overlap_totals':{
        'heavy_atom_pairs_below_2.0A':0},'missing_region_min_distance_A':12.}
    row={'schema':geom.SCHEMA,'definition_sha256':geom.definition_sha256(rules),
        'rule_profile':{'id':rules['id'],'sha256':digest(rules)},'canonical_evaluation_result_ref':REF,
        'evaluator_profile_sha256':EVAL,
        'flags':{key:copy.deepcopy(flags) for key in ('frozen_design_input','canonical_L_prediction')}}
    mutate(row)
    path=tmp_path/'geometry.json';path.write_text(json.dumps(row))
    return {'status':'review_required','reason':'bound_review_requires_review','reviews':[
        {'automated':True,'status':'review_required','path':str(path),'sha256':file_sha256(path)}]}


def run(a,g,config=CONFIG):
    return apply_policy(a,g,config=config)


def test_explicit_admission_preserves_geometry_and_default(tmp_path):
    a=admission();g=receipt(tmp_path);before=copy.deepcopy((a,g))
    assert run(a,g,{'proton':{}}) is a
    out=run(a,g)
    assert out['status']=='admissible' and out['tier']=='PH-P0'
    assert out['common']['geometry_status']=='review_required'
    assert out['geometry_evidence']==g and not out['exploratory_geometry_admission']
    assert 'full_target_geometry_not_resolved' not in out['reasons']
    assert (a,g)==before


@pytest.mark.parametrize('change',[
    lambda r:r['flags'].pop('canonical_L_prediction'),
    lambda r:r['flags']['frozen_design_input']['trimer_overlap_totals'].update(heavy_atom_pairs_below_2A=100,**{'heavy_atom_pairs_below_2.0A':10}),
    lambda r:r['flags']['canonical_L_prediction'].update(configured_cleft_engaged=False),
    lambda r:r.update(prediction_mapping_error='unresolved'),
    lambda r:r.update(canonical_evaluation_result_ref={**REF,'local_id':'other'}),
    lambda r:r.update(evaluator_profile_sha256=digest('other')),
    lambda r:r.update(definition_sha256=digest('old')),
    lambda r:r['flags']['frozen_design_input'].pop('trimer_overlap_totals'),
])
def test_geometry_diagnostics_do_not_veto_parent_quality(tmp_path,change):
    assert run(admission(),receipt(tmp_path,change))['status']=='admissible'


@pytest.mark.parametrize('change',[
    {'common':{'known_control':True}}, {'common':{'sequence_mapping_valid':False}},
    {'common':{'target_unchanged':False}}, {'common':{'files_verified':False}},
    {'common':{'complete_L':False}}, {'unresolved':('target_mapping_unresolved',)},
])
def test_other_common_contracts_remain_required(tmp_path,change):
    assert run(admission(**change),receipt(tmp_path))['status']!='admissible'


def test_strict_only_even_if_ph_p1_qualified_and_geometry_clear(tmp_path):
    a=admission(metrics={'pLDDT':85.,'ipTM':.85,'scRMSD':2.,'iPAE':.4},
        common={'geometry_status':'clear'},qualification={'status':'qualified'})
    assert a['status']=='admissible'
    assert run(a,{'status':'clear'})['status']=='ineligible'


def test_diagnostic_review_hash_and_conflicts_do_not_authorize_execution(tmp_path):
    g=receipt(tmp_path);g['reviews'][0]['sha256']=digest('wrong')
    assert run(admission(),g)['status']=='admissible'
    g=receipt(tmp_path);g['reason']='conflicting_or_invalid_geometry_reviews'
    assert run(admission(),g)['status']=='admissible'


@pytest.mark.parametrize('config',[
    {'proton':{'geometry_admission_policy':True}},
    {'proton':{'geometry_admission_policy':'unknown'}},
])
def test_policy_types_and_scope(config):
    with pytest.raises(ValueError):selected_policy(config)


@pytest.mark.parametrize('drift',['policy','cleft','canonical_evaluation_ref','foreign_origin'])
def test_registry_reopen_and_same_status_evidence_drift(tmp_path,monkeypatch,drift):
    """Synthetic ledger integration; no real geometry/native qualification claim."""
    from trex.archive import Archive
    from trex.execution.tranche_controller import TrancheController
    from trex.proton.profiles import FROZEN_SHA256,STRUCTURAL_OFF_PROFILE_ID
    from trex.proton.registry import admit_campaign_parents,load_parent
    from trex.tests.fixtures.proton_auto_admission import build,add_design,complete_L,STRICT
    setup=tmp_path/'setup';setup.mkdir()
    old,target,binder=build(setup,monkeypatch)
    config=copy.deepcopy(old.config);config['observation_profile']='canonical_af2_binder_aligned'
    from trex.evaluation_policy import resolve
    config['resolved_evaluation_policy'] = resolve(config['observation_profile']).document()
    config['proton'].update(geometry_admission_policy=POLICY,
        solver_profile_sha256=FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID])
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE','canonical_af2_binder_aligned')
    controller=TrancheController(Archive(tmp_path/'new_archive'),target=old.target,target_pdb=old.target_pdb,config=config)
    controller.ledger.qualify_evaluator(receipt_sha256=digest('fixture'),healthy=True)
    _,design=add_design(controller,target,binder,tmp_path,'d0')
    oid,_=complete_L(controller,tmp_path,STRICT,'d0')
    obs=controller.ledger.read()['obligations'][oid]
    g=receipt(tmp_path)
    row=json.loads((tmp_path/'geometry.json').read_text())
    row.update(subject_sha256=file_sha256(design),target_profile_sha256=digest(controller.target_profile),
        evaluator_profile_sha256=digest(controller.evaluator),canonical_evaluation_result_ref=obs['receipt_ref'],
        status='review_required',automated=True,
        review={'reviewer':'automated:fixture','rationale':'synthetic integration fixture',
                'files':{str(design):file_sha256(design)}})
    directory=controller.archive.root/'proton_registry/geometry_reviews';directory.mkdir(parents=True)
    path=directory/'fixture.json';path.write_text(json.dumps(row))
    if drift=='foreign_origin':
        # A locally hash-bound row must not claim a different archive namespace.
        # Match the role projection's existing external-origin rejection.
        from dataclasses import replace
        from trex.proton.registry import campaign_parent_entries,CampaignView
        from trex.schemas import ResultRecord,to_jsonable
        rows={r.result_id:[r] for r in controller.archive.iter_records(ResultRecord)}
        oldrow=rows[obs['source_ref']['local_id']][0]
        altered=replace(oldrow,bins={**oldrow.bins,'archive_id':'foreign-archive'})
        rows[altered.result_id]=[altered]
        state=copy.deepcopy(controller.ledger.read())
        state['obligations'][oid]['source_ref']['row_sha256']=digest(to_jsonable(altered))
        view=CampaignView.from_adapter(controller,ledger_state=state)
        entry,=campaign_parent_entries(view,index=rows)
        assert entry['status']=='incomplete' and entry['admission'] is None
        return
    entry,=admit_campaign_parents(controller)['entries']
    assert entry['status']=='admissible' and entry['geometry']['status']=='review_required'
    reopened=TrancheController(controller.archive,target=old.target,target_pdb=old.target_pdb,config=config)
    loaded=load_parent(reopened,entry['registration_id'])
    assert loaded['admission']['parent_criteria']['plddt_min'] == 90.
    if drift=='policy':
        reopened.config=copy.deepcopy(config);reopened.config['proton'].pop('geometry_admission_policy')
    else:
        if drift=='cleft':row['flags']['canonical_L_prediction']['configured_cleft_engaged']=False
        else:row['canonical_evaluation_result_ref']={**row['canonical_evaluation_result_ref'],'local_id':'other'}
        path.write_text(json.dumps(row))  # status stays review_required
    assert load_parent(reopened,entry['registration_id'])
