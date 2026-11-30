"""Fixtures and helpers that ``test_exact_recent_routes.py`` shares with other test modules."""

import json
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
from trex.evidence import route_ledger as routes
from trex.evidence.recent_window import bounds
from trex.evaluation_policy import record_binding
from trex.identity import digest
from trex.schemas import ActionCandidate, ResultRecord


NOW=10000.


WINDOW=bounds(NOW,.5)


def pair(name,stamp,*,beam=4,strict=True,cluster=None,policy=None,target='t',parent=None):
    action=ActionCandidate('C-'+name,[],parent,'complexa_beam',{'beam_width':beam,'nsteps':200})
    root=ResultRecord('G-'+name,[action.candidate_id],target,action.method_family,{},.1,'ok',
        bins={'worker_launch_key':'worker-'+name,'worker_observed_at':str(NOW-5000),
              'effective_launch_config':json.dumps({'effective_config':action.config_delta})})
    bins={'refilter_source':root.result_id,'refilter_role':'canonical_score_conversion',
        'observation_profile':STRUCTURAL_BINDER_PROFILE,'evaluation_status':'complete',
        'canonical_primary':'true','canonical_evaluation_class':'strict' if strict else 'valid_nonstrict',
        'evaluation_key':digest('evaluation-'+name),'worker_launch_key':'eval-worker-'+name}
    if stamp is not None:bins['worker_observed_at']=str(stamp)
    if cluster is not None:bins['foldseek_su']=cluster
    if policy is not None:bins.update(record_binding(policy))
    measured=ResultRecord('E-'+name,['Eval-'+name,root.result_id],target,'structure_refilter',
        {'pLDDT':95.,'iPAE':.15,'binder_scRMSD':1.} if strict else {'pLDDT':75.,'iPAE':.4,'binder_scRMSD':3.},.02,'ok',bins=bins)
    return action,root,measured


def built(*cases,window=WINDOW,status='ok'):
    results=[];spawning={};actions={}
    for action,root,measured in cases:
        results.extend([root,measured]);spawning[root.result_id]=action;actions[action.candidate_id]=action
    return routes.build(results,spawning,actions,{},recent_window=window,su_status=status),results,spawning
