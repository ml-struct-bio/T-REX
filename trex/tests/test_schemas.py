"""Sanity: every dataclass roundtrips to JSON."""
from __future__ import annotations
import json
from trex.schemas import CandidateDecision, HypothesisCard, ResultRecord, RouteRecord, RouteStageRecord, RuntimeBucket, TargetConstraint, to_jsonable

def _roundtrip(record):
    from trex.record_reconstruction import _reconstruct
    data = json.loads(json.dumps(to_jsonable(record)))
    assert data == to_jsonable(record)
    assert to_jsonable(_reconstruct(type(record), data)) == data

def test_target_constraint_roundtrip():
    _roundtrip(TargetConstraint(target_id='cd45', target_class='receptor'))

def test_result_record_roundtrip():
    _roundtrip(ResultRecord(result_id='r1', parent_ids=['p1'], target_id='cd45', method_family='complexa_beam',  metrics={'pLDDT': 85.0, 'iPAE': 0.3},   gpu_h=1.2, exit_status='ok'))

def test_hypothesis_card_roundtrip():
    h = HypothesisCard(hypothesis_id='h1', tick_created=1, evidence_refs=['e1'], description='iPAE improves with MPNN redesign', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in ['proteinmpnn_redesign']])
    _roundtrip(h)

def test_candidate_decision_reasoning_trace_roundtrip():
    _roundtrip(CandidateDecision(candidate_id='c1', mode='rescue', evidence_refs=['r1'], reasoning_trace='\n'.join([text for text in ['r1 is an iPAE-only near-miss', 'canonical refilter can test the route', 'rank this candidate in rescue'] if text])))

def test_runtime_bucket_roundtrip():
    _roundtrip(RuntimeBucket(bucket_id='rb1', container_digest='sha256:abc', ckpt_digests={'complexa': 'sha256:def'}, scoring_script_digest='sha256:ghi', calibration_version='v1', created_at='2026-05-24T00:00:00Z'))

def test_route_record_roundtrip():
    _roundtrip(RouteRecord(route_id='route_1', origin_family='BoltzGen', origin_artifact_id='art_1', parent_quality_stratum='raw_only_external', runtime_bucket_id='rb1', stages=[RouteStageRecord(stage='refilter', input_count=10, converted_count=8, failed_count=2)], matched_control_route_ids=[], credit_status='provisional_until_control', stage_credit={'generator': 0.2, 'refilter': 0.3}))
