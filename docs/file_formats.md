# File formats and presentation names

`schema` names the document type. For example, a campaign input has:

```yaml
schema: trex.campaign
```

`trex-analyze schema --json` describes archive streams, fields and joins directly.

Current presentation settings use names that describe their behavior:

| Setting | Choices |
| --- | --- |
| `context_preset` | `core`, `goals`, `legacy` |
| `context_profile` | `compact`, `shared_evidence`, `goal_context`, `legacy` |
| `output_profile` | `supervisor_explanation`, `explicit_explanation`, `legacy` |
| `reference_profile` | `full_refs` |
| `assessment_profile` | `advisory`, `legacy` |
| `execution_example_counts` | `{recent, failure, su}`, each an integer >= 0; default 4 each |

`assessment_profile: advisory` adds the Planner's optional advisory assessments of its
hypotheses (`unresolved`, `supported`, `contradicted` or `mixed`); `legacy` leaves them
out.

`execution_example_counts` sets how many recorded executions per method family the LLMs
see for each reason (recent, failed, contributed an SU). Each example carries its
settings, outcomes and costs, about 2 to 4 KB, and the examples are not shortened to fit
the request, so a long run that tries many families can approach the request size limit.
For example, nine families with three examples each add about 80 KB. Lower counts
(for example `{recent: 2, failure: 2, su: 2}`) keep long runs smaller; execution and
scoring are unchanged.

`core` and `goals` expand into the existing presentation fields. Individual fields
are alternatives to a preset, not additional overrides. These names select
presentation behavior; they do not change native methods, success thresholds,
resource budgets or enable a goal tool.

Readers accept only the names in the table above; other names are rejected. `goals` is a presentation preset: it does not declare secondary
goals. The preset definitions and field validators are in
[context_profiles.py](../trex/context_profiles.py).

## Observation and profile names

Current campaign examples and LLM inputs use descriptive names:

| Field | Examples | Meaning |
| --- | --- | --- |
| Observation `protocol_id` | `mouse_af2_refold`, `esmfold2_complex_prediction`, `protenix_target_comparison` | The frozen measurement contract |
| Observation `kind` | `af2_refold`, `mouse_refold`, `complex_prediction`, `energy_decomposition` | The requested operation |
| Campaign profile | `structural_campaign`, `llm_adaptive`, `sequence_evaluation_batches` | The existing campaign policy |

Protocol availability is reported in one `observation_protocols` map. Each entry
has `executable`; unavailable entries explain why they cannot run. A readable
name does not enable an unavailable tool or change its parameters, evaluation
thresholds, costs or native model.

The observation registry looks up the supplied protocol ID. An unregistered ID
raises `observation_protocol_unknown`. Use the ID recorded in the frozen input
when tracing an observation. See the [protocol registry](../trex/observations/protocols.py).

## Record joins

A candidate reaches its worker through `candidate_id` → `launch_id` → `DispatchRecord`:

| Record | Keys | Meaning |
| --- | --- | --- |
| `ActionCandidate` (`action_candidates.jsonl`) | `candidate_id` | The executable candidate |
| `LaunchDecision` (`launch_decisions.jsonl`) | `launch_id`, `candidate_id` | `status` is `selected` or `rejected`; `selected` does not mean that a worker started |
| `DispatchRecord` (`dispatch_records.jsonl`) | `launch_id`, `candidate_id` | One event: `started` is the only proof that a worker ran; `dispatch_deferred` is a temporary hold; `dispatch_failed` is a failure before the start; `parse_failed` is a failure to read the worker's output |
