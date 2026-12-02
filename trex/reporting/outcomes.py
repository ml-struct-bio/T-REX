"""Existing read-only outcome joins, shared by report entry points."""
import hashlib
import json
from trex.analysis import _read_jsonl
from trex.identity import digest


def execution_outcomes(root):
    path=root/'sequence_tranches.json'
    if not path.exists():
        return {'status':'unavailable','source':str(path)}
    raw=path.read_bytes()
    state=json.loads(raw)
    results, errors=_read_jsonl(root/'result_records.jsonl')
    by_id={}
    for row in results:
        by_id.setdefault(row.get('result_id'),[]).append(row)
    batches=[]
    for bid,batch in state['batches'].items():
        observations=[]
        for oid in batch['observation_ids']:
            obligation=state['obligations'][oid]
            ref=obligation.get('receipt_ref')
            matches=by_id.get((ref or {}).get('local_id'),[])
            match=matches[0] if len(matches)==1 else None
            verified=bool(match and digest(match)==ref['row_sha256'])
            observations.append({
                'obligation_id':oid,'status':obligation['status'],
                'canonical_primary':obligation.get('canonical_primary'),
                'source_ref':obligation['source_ref'],'receipt_ref':ref,
                'result_join':('hash_verified' if verified else 'mismatch_or_ambiguous'
                               if matches else 'not_recorded'),
                'metrics':match['metrics'] if verified else None,
                'attempts':obligation['attempts'],
                'failure_class':obligation.get('failure_class'),
                'failure_reason':obligation.get('failure_reason'),
                **({'evaluation_source':obligation['evaluation_source']}
                   if obligation.get('evaluation_source') else {})})
        batches.append({'candidate_id':bid,'method_family':batch.get('method_family'),
            'approved_candidate':batch.get('approved_candidate'),
            'approved_launch':batch.get('approved_launch'),
            'dispatch_state':batch.get('dispatch_state'),
            'batch_sealed':batch['batch_sealed'],
            'charged_gpu_h':batch['charged_gpu_h'],'observations':observations})
    return {'status':'read','source':str(path),'sha256':hashlib.sha256(raw).hexdigest(),
            'ledger_revision':state['revision'],'result_parse_errors':errors,'batches':batches,
            'scope':'Eventual ledger outcomes at audit time, NOT facts available at an earlier decision. '
                    'Join to decisions by exact candidate_id; no inferred launch SU or reconstructed past context.'}
