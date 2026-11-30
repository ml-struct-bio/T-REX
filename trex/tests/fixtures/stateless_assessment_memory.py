"""Fixtures and helpers that ``test_stateless_assessment_memory.py`` shares with other test modules."""

from trex import assessment_memory as memory
from trex.identity import digest, RecordRef
from trex.schemas import HypothesisCard, LLMCallRecord, to_jsonable


def question(qid='immutable-question'):
    return HypothesisCard(qid, 1, 'Would this declared sampling change improve useful yield? Use measured quality, novelty and worker allocation cost to reconsider this route.', [], proposals=[{'method_family': 'rfd4_proteina', 'config_delta': {}}])


def update(hypothesis, previous=None, *, archive_id="00000000-0000-0000-0000-000000000001", **changes):
    return {'question_id': hypothesis.hypothesis_id, 'assessment': 'mixed', 'reason': 'Confidence alone does not establish affinity or specificity.', 'evidence_refs': [], 'contrary_evidence_refs': [], 'supersedes_assessment_id': previous, 'scope_ref': RecordRef(archive_id, 'hypothesis', hypothesis.hypothesis_id, digest(to_jsonable(hypothesis))).to_dict(), 'evidence_signature': memory.evidence_signature(hypothesis, {}), **changes}


def call(cid, rows):
    return LLMCallRecord(cid, 'tick', 'planner', 'test', None, 'hash', 1.0, 1, 1, 'ok', 0.6, False, False, provider_usage={memory.COMMITTED_UPDATES: rows, 'resolved_model_status': 'verified'})
