"""Synthetic goal observations in the real local campaign; no provider/native calls."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,os
from trex import live_tick,target_diagnostics
from trex.identity import digest
from trex.schemas import PlannerOutput,SupervisorOutput
from trex.tests.fixtures.route_snapshot_consistency import _record_settled_parent_route,_capture,_config
GOALS=[{'id':'fixture_endpoint','description':'A declared synthetic assay endpoint.'},{'id':'second_endpoint','description':'A second independently authored endpoint.'}]

def _case(campaign,target_campaign,monkeypatch,mode):
 adapter,candidate,snapshots=_record_settled_parent_route(campaign)
 goals=[] if mode.startswith('su-only') else deepcopy(GOALS)
 target_campaign(adapter.target.target_id,goals=goals)
 path=Path(os.environ['TREX_TARGET_CONTEXT']);data=json.loads(path.read_text())
 data['diagnostics']={'enabled_groups':['mouse_conservation'] if goals and mode.endswith('-enabled') else []}
 path.write_text(json.dumps(data));monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
 monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY',raising=False)
 monkeypatch.setenv('TREX_TARGET_DIAGNOSTICS_DIR',str(adapter.archive.root/'fixture_goal_reports'))
 adapter.config['campaign']['context_profile']='shared_evidence';reads=[]
 def synthetic_report(record,directory=None,*,include_propka=True):
  reads.append(record.result_id)
  return {'status':'computed','metrics':{'binder_interface_his_count':2,'human_mouse_interface_identity':.25,'human_mouse_contact_pair_weighted_identity':.625},
   'artifact_sha256':digest(record.result_id),'target_context_sha256':os.environ['TREX_TARGET_CONTEXT_SHA256'],
   'input_structure_sha256':digest('synthetic pose'),'protocol_sha256':digest('synthetic goal protocol'),'pose_source':record.method_family}
 monkeypatch.setattr(target_diagnostics,'read_report',synthetic_report)
 return adapter,candidate,snapshots,reads,goals,path.read_bytes()

def _run_both(adapter,monkeypatch):
 seen=[]
 def planner_answer(evidence,**kwargs):
  seen.append(_capture('planner',adapter,evidence,kwargs))
  return PlannerOutput(True,True,None,[],'Keep the fixture budget.','{}',{'resolved_model_status':'verified'})
 def supervisor_answer(evidence,hypotheses,candidates,**kwargs):
  seen.append(_capture('supervisor',adapter,evidence,kwargs,hypotheses,candidates))
  return SupervisorOutput(True,True,None,{},[],'Keep the fixture budget.','{}',{'resolved_model_status':'verified'},[])
 monkeypatch.setattr(live_tick,'call_planner',planner_answer);monkeypatch.setattr(live_tick,'call_supervisor',supervisor_answer)
 live_tick.run_live_tick(adapter.archive,adapter.target,tick_id='goal-observation-live',tick_id_int=2,elapsed_wall_h=.01,remaining_wall_h=1.,available_slots_override=1,cfg=_config())
 assert [item['role'] for item in seen]==['planner','supervisor']
 return seen
