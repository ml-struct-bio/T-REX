"""Fixtures and helpers that ``test_selected_work_parent_delivery.py`` shares with other test modules."""

from dataclasses import replace
import json
from types import SimpleNamespace
from trex.execution import campaign_runtime as runtime
from trex.identity import RecordRef, digest
from trex.schemas import ResultRecord, to_jsonable
from trex.work_records import capture
from trex.execution.worker_accounting import launch_key


def add_parent_run(ready, *, children=1, stale=False, current=False):
    adapter,evidence,hypothesis,seed=ready
    root=ResultRecord('parent-R',[seed.candidate_id],adapter.target.target_id,'complexa_beam',{},2.,'ok',
        bins={'worker_launch_key':'parent-worker','effective_launch_config':json.dumps({'beam_width':4,'nsteps':200})})
    adapter.archive.append(root)
    ref=RecordRef(adapter.origin,'result',root.result_id,digest(to_jsonable(root))).to_dict()
    actions=[seed];results=[root];spawning={root.result_id:seed};slots=[]
    for i in range(children):
        contract={'execution_parent_ref':{**ref,'row_sha256':digest('different revision')} if stale else ref}
        child=replace(seed,candidate_id='C-child-'+str(i),method_family='proteinmpnn_redesign',
            parent_result_id=root.result_id,config_delta={'temperature':.1+i/10},intent_contract=contract)
        adapter.archive.append(child);actions.append(child)
        slot=SimpleNamespace(busy=True,cand=child,tick_id='T-child',out_dir='/recorded/child-'+str(i),
            slot_id=i,launched_at=100.+i)
        if current:slots.append(slot)
        record=ResultRecord('child-R-'+str(i),[child.candidate_id,root.result_id],adapter.target.target_id,
            child.method_family,{},.1,'ok',bins={'worker_launch_key':launch_key(slot),
                'effective_launch_config':json.dumps({'temperature':.1+i/10})})
        adapter.archive.append(record);results.append(record);spawning[record.result_id]=child
    # New proposals are not observed historical executions and must not crowd out a parent.
    for i in range(40):
        proposal=replace(seed,candidate_id='unexecuted-'+str(i));adapter.archive.append(proposal);actions.append(proposal)
    snapshot=capture(slots,[],{a.candidate_id:a for a in actions})
    observed=runtime.project_evidence(adapter,evidence,actions=actions,classified_results=results,
        spawning_actions=spawning,current_work=snapshot,slots=1)
    return observed,ref,results,actions,spawning
