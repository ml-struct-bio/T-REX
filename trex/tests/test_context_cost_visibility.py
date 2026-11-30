import json
from dataclasses import replace
from trex.tests.fixtures.campaign_control import bridge, campaign
from trex.execution.provider_budget import ProviderBudget
from trex.execution.campaign_runtime import project
from trex.decision_context import prompt_view,core_view
from trex import planner,supervisor


def test_snapshot_cost_reaches_both_roles_and_core_without_mutation(campaign):
 adapter,evidence=campaign
 budget=ProviderBudget(adapter.archive.root)
 budget.initialize(dict(max_cost_usd=300,max_attempts=8,max_prompt_bytes=1000000,max_output_tokens_per_call=32768))
 token=budget.reserve(prompt='known',max_output_tokens=100)
 budget.finish(token,usage={'cost_usd':75},failure='known-cost failed attempt')
 before=budget.path.read_bytes()
 context=project(adapter,evidence)
 facts=context['llm_budget']
 assert facts['reported_cost_usd']==75 and facts['remaining_cost_usd']==225
 assert facts['remaining_attempts']==7 and facts['unresolved_attempt_count']==0
 for supervisor_role in (False, True):
  assert core_view(prompt_view(context),supervisor=supervisor_role)['llm_budget']==facts
 evidence=replace(evidence,task_context=context)
 assert json.loads(planner.build_user_prompt(evidence,[],[]))['task_context']['llm_budget']==facts
 assert json.loads(supervisor.build_user_prompt(evidence,[],[]))['task_context']['llm_budget']==facts
 assert budget.path.read_bytes()==before
