"""Fixtures and helpers that ``test_route_snapshot_consistency.py`` shares with other test modules."""

from dataclasses import replace
import json
from trex import planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.identity import digest
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import action, built, campaign, launch
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tick.config import FoldseekConfig, LiveTickConfig, SequenceDedupConfig


def _record_settled_parent_route(campaign):
    """An exact-parent/config route costs 2.0 settled versus .25 returned GPU-h."""
    adapter, evidence = campaign
    hypothesis, candidate = built(evidence)
    assert candidate.parent_result_id == "r"
    assert candidate.config_delta["num_sequences"] == 2
    adapter.archive.append(hypothesis)
    adapter.archive.append(candidate)
    apply_actions(adapter, evidence.task_context,
                  [action(evidence, candidate, budget=3.)], [candidate],
                  decision_id="recorded-route-setup", selected_launches=[launch(candidate)])
    parent = next(row for row in adapter.archive.iter_records(ResultRecord)
                  if row.result_id == candidate.parent_result_id)
    output = replace(parent, result_id="recorded-parent-route-output",
                     parent_ids=[candidate.candidate_id], method_family=candidate.method_family,
                     gpu_h=.25,
                     bins={"effective_launch_config": json.dumps({"num_sequences": 1}),
                           "final_emission_ordinal": "0"})
    adapter.archive.append(output)
    adapter.observe_generation(candidate, cumulative_gpu_h=2., final=True)
    snapshots = {path.name: path.read_bytes()
                 for path in (adapter.archive.root / "evidence_snapshots").glob("*.json")}
    return adapter, candidate, snapshots


def _config():
    return LiveTickConfig(foldseek=FoldseekConfig(enabled=False),
                          sequence_dedup=SequenceDedupConfig(enabled=False))


def _capture(role, adapter, evidence, kwargs, hypotheses=(), candidates=()):
    context = evidence.task_context
    ref = context["summary_ref"]
    # Use the exact resolver bound by run_live_tick.bind_roles().
    expanded, = kwargs["context_resolver"]([ref])
    direct, = runtime.resolve_context_refs(adapter, context, [ref])
    assert expanded == direct and expanded["ref"] == ref
    assert digest(expanded["row"]) == ref["row_sha256"]
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, [], []))
    else:
        body = json.loads(supervisor.build_user_prompt(evidence, list(hypotheses), list(candidates)))
    return {"role": role, "evidence": evidence, "context": context,
            "source": expanded["row"], "body": body}


def _prepared_case(campaign, target_campaign):
    adapter, candidate, snapshots = _record_settled_parent_route(campaign)
    target_campaign(adapter.target.target_id)
    records = list(adapter.archive.iter_records(ResultRecord))
    spawning = {"recorded-parent-route-output": candidate}
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    evidence = replace(_empty_evidence(), target_id=adapter.target.target_id,
                       tick_id="route-update-source")
    prepared = runtime.project_evidence(adapter, evidence, classified_results=records,
                                        spawning_actions=spawning)
    return adapter, candidate, snapshots, records, spawning, prepared
