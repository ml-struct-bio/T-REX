#!/usr/bin/env python3
"""CPU-only Build/selection replay of explicitly frozen, already validated decisions.

This is a developer parity harness, not a production approval or dispatch command.
Run this script in separate old/new Python environments with the same fixture;
compare the JSON outputs. It neither asks a model nor reserves/dispatches work.
Raw-response schema/identity validation and worker execution are outside its scope.
"""
import argparse
import json
import os
from pathlib import Path

from trex.archive import _reconstruct
from trex import campaign_contract
from trex.output_compaction import adapt_supervisor
from trex.schemas import EvidenceSummary, HypothesisCard, SupervisorOutput, to_jsonable
from trex.supervisor import _materialize_decisions


def replay(case):
    evidence = _reconstruct(EvidenceSummary, case['evidence'])
    context = evidence.task_context
    previous = os.environ.get('TREX_CAMPAIGN_GOAL_PROFILE')
    os.environ['TREX_CAMPAIGN_GOAL_PROFILE'] = context['profile']
    try:
        campaign_contract.shared_context(evidence)  # Original context hash must verify.
        cards = [_reconstruct(HypothesisCard, row) for row in case['hypotheses']]
        candidates, rejected = campaign_contract.build_with_rejections(cards, evidence)
        by_id = {c.candidate_id: c for c in candidates}
        profile = context.get('output_profile', 'legacy')
        if profile == 'legacy':
            obj, adaptation = case['response'], {'profile':'legacy','operation':'none'}
        else:
            obj, adaptation = adapt_supervisor(case['response'], by_id, profile=profile)
        supervisor = SupervisorOutput(valid=case['recorded_valid'], abstain=case['abstain'],
            fail_reason=None,
            mode_mixture=obj.get('mode_mixture', {}),
            candidate_decisions=_materialize_decisions(obj),
            rationale=obj.get('rationale', ''), raw_text='', usage=case['usage'], actions=obj.get('actions', []))
        launches, debug = campaign_contract.select_launches(evidence, candidates, supervisor,
            slots=context['dispatch_slots'], tick_id=evidence.tick_id, fallback_reason=None)
        # Native request material to compare, before resource reservation or execution.
        queue = [{'launch': to_jsonable(launch), 'candidate': to_jsonable(by_id[launch.candidate_id])}
                 for launch in launches]
        recorded = {c['candidate_id']: c for c in case.get('recorded_candidates', [])}
        return {'provenance': case['provenance'], 'built': to_jsonable(candidates),
                'rejections': to_jsonable(rejected), 'selection': to_jsonable(launches),
                'selection_debug': debug, 'queue_material': queue, 'adapter': adaptation,
                'recorded_candidate_matches': {key: to_jsonable(value) == recorded.get(key) for key,value in by_id.items()}}
    finally:
        if previous is None:
            os.environ.pop('TREX_CAMPAIGN_GOAL_PROFILE', None)
        else:
            os.environ['TREX_CAMPAIGN_GOAL_PROFILE'] = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cases = json.loads(args.fixture.read_text())
    if not isinstance(cases, list) or not cases:
        parser.error('A nonempty frozen case list is required')
    if args.output.resolve() == args.fixture.resolve():
        parser.error('Output must not overwrite the frozen fixture')
    outputs = [replay(case) for case in cases]
    args.output.write_text(json.dumps(outputs, sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    main()
