"""Fixtures and helpers that ``test_decision_memory.py`` shares with other test modules."""

from trex.decision_memory import episodes
from trex.identity import RecordRef, digest
from trex.candidate_hypotheses import hypothesis_ref
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable


ORIGIN = "11111111-1111-4111-8111-111111111111"


def fixture():
    row={'metrics':{'pLDDT':89.123456789}}
    ref=RecordRef(ORIGIN,'result','same-local-id',digest(row))
    question=HypothesisCard('episode-question',1,'Measure the declared comparison.',[],
        proposals=[{'method_family':'pxdesign','config_delta':{}}],comparison_refs=[{'ref':ref.to_dict()}])
    source=hypothesis_ref(question,archive_id=ORIGIN)
    candidate=ActionCandidate('b',[source],None,'pxdesign',{},intent_contract={
        'snapshot_id':digest('before'),'execution_parent_ref':None,'primary_comparison_ref':ref.to_dict(),
        'frozen_parent':None,'frozen_metric_reference':None})
    counts=dict(obligation_closed=True,invalid_final_rows=0,unselected_tail=35,
        pool_evaluation_complete=False,valid_canonical_evaluation_complete=1)
    state={'revision':2,'scientific_decisions':{'d':{'actions':[],'approved_candidate_ids':['b'],'snapshot_id':digest('before')}},
        'batches':{'b':{'batch_sealed':True,'dispatch_state':'closed','method_family':'pxdesign','charged_gpu_h':.1,
            'observation_ids':['o'],'approved_candidate':to_jsonable(candidate)}},
        'obligations':{'o':{'status':'complete','receipt_ref':ref.to_dict(),'attempts':[{'charged_gpu_h':.05}]}}}
    return state,{'batches':{'b':counts}},[(ref,row),(source,to_jsonable(question))]


def project(state, summary, entries):
    return episodes(ORIGIN, state, summary, entries, target_profile={"scope": "full"}, evaluator={"seed": 0})
