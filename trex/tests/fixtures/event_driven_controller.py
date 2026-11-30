"""Fixtures and helpers that ``test_event_driven_controller.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
import json
from trex.controller import LENGTHS_PER_TARGET
from trex.schemas import ActionCandidate, TargetConstraint


def _cand(family: str='complexa_beam', cid: str='c1') -> ActionCandidate:
    return ActionCandidate(candidate_id=cid, parent_result_id=None, method_family=family, config_delta={}, hypothesis_refs=[])


def _record_frozen_runtime(directory, candidate):
    """Provide actual current launch-owned runtime metadata for synthetic parser fixtures."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'launch.json').write_text(json.dumps({
        'candidate_id': candidate.candidate_id, 'family': candidate.method_family,
        'method_definition': {'family':candidate.method_family,'runtime_bucket_id': 'rb_unbound'},
    }))


def _developer_dispatch_contract(family, target_id):
    """Uncertified plumbing fixture declaring its unchanged controller lengths.

    No qualification/evaluator proof is claimed. Lease/admission behavior is
    covered separately by the controller tests.
    """
    from types import SimpleNamespace
    from trex.controller import LENGTHS_PER_TARGET
    lengths = LENGTHS_PER_TARGET.get(target_id, (80, 150))
    config = {'require_qualification': False, 'campaign': {'capabilities': {
        family: {'execution_contract': {'length_domain': {
            'minimum': lengths[0], 'maximum': lengths[1]}}}}}}
    return SimpleNamespace(config=config, guarded_dispatch=lambda _candidate, launch: launch())


def _target(tid: str='t1') -> TargetConstraint:
    return TargetConstraint(target_id=tid, target_class='c')
