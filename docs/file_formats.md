# File formats and presentation names

A document's `schema` identifies its contents. For example:

```yaml
schema: trex.campaign
```

This means “campaign input.” It is not a code revision, campaign tick, or run
counter. Git commit/source hashes identify the implementation; the installed
package has its own ordinary package version. Actual scientific protocol IDs
identify the evaluation or method contract used for a measurement.

`trex-analyze schema --json` describes archive streams, fields and joins directly.

Current presentation settings use names that describe their behavior:

| Setting | Choices |
| --- | --- |
| `context_preset` | `core`, `goals`, `legacy` |
| `context_profile` | `compact`, `shared_evidence`, `goal_context`, `legacy` |
| `output_profile` | `supervisor_explanation`, `explicit_explanation`, `legacy` |
| `reference_profile` | `full_refs`, `aliases` |
| `assessment_profile` | `advisory`, `legacy` |
| `execution_example_counts` | `{recent, failure, su}`, each an integer >= 0; default 4 each |

`assessment_profile: advisory` adds the Planner's optional advisory assessments of its
hypotheses (`unresolved`, `supported`, `contradicted` or `mixed`); `legacy` leaves them
out. The Planner's state assessment always uses the common six-label vocabulary; no
presentation setting changes it.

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
| Observation `protocol_id` | `canonical_af2_structural_target_aligned`, `mouse_af2_refold`, `protenix_target_comparison` | The frozen measurement contract |
| Observation `kind` | `af2_refold`, `mouse_refold`, `complex_prediction`, `energy_decomposition` | The requested operation |
| Campaign profile | `structural_campaign`, `llm_adaptive`, `sequence_evaluation_batches` | The existing campaign policy |

Protocol availability is reported in one `observation_protocols` map. Each entry
has `executable`; unavailable entries explain why they cannot run. A readable
name does not enable an unavailable tool or change its parameters, evaluation
thresholds, costs or native model.

The observation registry looks up the supplied protocol ID. An unregistered ID
raises `observation_protocol_unknown`. Use the ID recorded in the frozen input
when tracing an observation. See the [protocol registry](../trex/observations/protocols.py).

## Candidate review records

A Supervisor candidate review uses `candidate_id`, `mode`, `evidence_refs`,
`global_rank` and `reasoning_trace`. In the current Supervisor output contract,
the rank is a positive JSON integer and the trace explains the priority and
what the action is expected to achieve or clarify.

When reading a stored row, the typed archive reader rejects keys that the record
type does not define. If `global_rank` or
`reasoning_trace` is absent, the dataclass defaults are `None` and an empty
string, respectively. These defaults describe missing archive data. See the
[record types](../trex/schemas.py) and [reader](../trex/record_reconstruction.py).

## Scientific action explanations

Current Supervisor actions use one nonblank reason string connecting justification
with useful anticipated outcome/information. The six common required members are
`request_id`, `action`, `snapshot_id`, `subject_ref`, `reason_refs` and `reason`. Verb-specific execution
fields remain.
CandidateDecision.reasoning_trace belongs to a candidate review; actions[].reason
belongs to a command, including controls with no new candidate.

For example, a Supervisor can request another evaluation and explain what it
expects to learn in `reason`. The resulting measurements are recorded separately.

## Lifecycle identifier ownership

| Field | Meaning |
| --- | --- |
| ActionCandidate.candidate_id | Executable candidate identity |
| LaunchDecision.candidate_id | Reference to that candidate |
| LaunchDecision.launch_id | Selection/admission record identity |
| LaunchDecision.tick_id | Selection round |
| DispatchRecord.candidate_id | Dispatched candidate |
| DispatchRecord.launch_id | Reference to the selection record |
| DispatchRecord.tick_id | Dispatch round, which can be later |

Name each ID with its owning record and treat its value as opaque.
For example, a dispatch for candidate `C1` that cites launch `L1` links to that
selection only if the archive contains exactly one record with launch ID `L1`
and that record selects `C1`. If the archive contains only `L2` for `C1`, the
dispatch remains recorded and its source selection is unresolved.
See the [launch attribution tests](../trex/tests/test_report_launch_integrity.py).

## Launch selection status

A `LaunchDecision` records six fields: `launch_id`, `tick_id`, `candidate_id`,
`status`, `mode`, and `system_reason`. Its `status` is either `selected` or
`rejected`. Only `selected` counts as a decision to execute the candidate.

To confirm that a worker started, look for a linked `DispatchRecord` with
`status = "started"`. A selection alone does not establish that the worker ran.
See the [launch selection status tests](../trex/tests/test_launch_selection_status.py).

## Launch reason ownership

Suppose the Supervisor selects a candidate for another evaluation, and the worker
then fails to start. Each record explains a different part of that sequence.

| Field | What it explains | Example |
| --- | --- | --- |
| `CandidateDecision.reasoning_trace` | Why the Supervisor chose the candidate | “Repeat the evaluation to check whether the earlier result holds.” |
| `LaunchDecision.system_reason` | A system reason for the selection or rejection | `null` for an ordinary Supervisor selection |
| `DispatchRecord.system_reason` | What happened during dispatch | `OSError: executable missing` |

The dispatch reader reads only `system_reason`.

The report attaches Supervisor reasoning to a launch only when the ledger's
approved launch matches the full launch record, the batch and approved candidate
agree on the candidate ID, and the decision identified by the batch's
`wave_request_id` includes that candidate in its approvals. The trace comes from
that decision's launch expectation for the candidate. The report marks a verified
link with a recorded trace as `matched_approval`. A missing trace or link leaves
the reasoning unavailable, and conflicting approvals are reported as `conflict`.
See the [report lookup](../trex/reporting/decisions.py) and
[dispatch reason tests](../trex/tests/test_dispatch_system_reason.py).

For each displayed Planner or Supervisor call, `path_citations` checks distinct
literal paths rooted at `task_context`, `evidence`, or a supported lookup block
(`context_pages`, `context_expansions`, `context_scope_results`,
`context_structure_summaries`, `context_dependency_evidence`). For example,
`task_context.methods.m.receipt_notes` may appear in the system message's
static context even when the user message contains only the method name.
`input_rounds` lists the one-based rounds in that call where the path exists.
A JSON null at the path counts as present. `no_target` means the exact spelling
was absent from the verified inputs. `input_unavailable` means an incomplete
input record prevented that conclusion. These checks describe what the role
could see. They do not establish whether a claim follows from the cited value.

In the Supervisor input, a GPU generation candidate’s `max_generation_gpu_h_now`
is the campaign balance available at the snapshot after reserving that candidate’s
initial canonical evaluations and retries. Candidates share the balance across
all workers. For example, with 0.692 GPU-h available, an evaluation reserve of
0.400 GPU-h leaves 0.292 GPU-h for generation. A reserve of 0.800 leaves zero.
The field is advisory. At commit the ledger checks the current balance under
its lock, including earlier approvals in the same decision. A campaign ceiling
rejection reports the required, available and missing GPU-h at that check.

By default each canonical evaluation attempt reserves its configured cap. The
worker releases the balance at settlement. A Complexa launch judged by Complexa's own
AF2 check (the default `canonical_af2_structural_target_aligned` profile) reserves no
canonical evaluation. With the experimental
`execution.evaluation_reservation: measured`, a new core evaluation initially
reserves zero. After eight completed attempts the ledger prices new core work at
the 95th percentile of its recorded attempt costs, bounded by the cap. Attempts
of different lengths share this estimate. Previously admitted work keeps its
reservation and actual cost is recorded even when it exceeds the reservation.
This policy can leave funds insufficient to evaluate every admitted sequence.

## Launch and dispatch integrity

Parse-failure records preserve the exact launch_id recorded by the worker's
started DispatchRecord, including missing or unresolved IDs.
Recovery attaches that original started record to the reconstructed worker slot.
Mode is resolved only from a unique selected launch with the same candidate;
neither a newer selection nor a candidate hint supplies a substitute.

The report checks associations against the full captured launch history before
filtering displayed ticks. Its derived unresolved_dispatch_records retain each
original dispatch row and a reason; they do not claim execution by the displayed
proposal. These are report-only values, not new archive fields or execution rules.
Valid dispatches from a different selection are not borrowed.

Offline archive validation accepts only `selected` and `rejected` for
`LaunchDecision.status`.
A dispatch with a nonempty `launch_id` absent from the launch records produces
an unknown-ID warning. An omitted, null or empty dispatch `launch_id` leaves
the source unresolved without that warning. Duplicate IDs in the launch records
are errors. When a dispatch links to a unique launch, their candidate IDs must
match. A `started` or `parse_failed` dispatch linked to a rejected launch is
an error. A `dispatch_failed` record may reference a rejected launch for the
same candidate when reporting a pre-start failure.
See the [archive validation tests](../trex/tests/test_launch_validation_integrity.py).

## Dispatch events and temporary deferral

DispatchRecord.status records one event, not a mutable job lifecycle:
started means a worker process began; dispatch_deferred means it was temporarily
held and retained for a later attempt; dispatch_failed records a pre-start failure;
parse_failed records failure to collect or interpret a worker's output. A later
start appends another event and does not overwrite a prior deferral.

Only a recorded `dispatch_deferred` status identifies a deferral. For example,
a row with status `dispatch_failed` and reason
`dispatch_fn returned None after bounded retries` counts as a failure. Reports classify certain `dispatch_failed` rows, such as
cancelled stale prefetches, as `cancelled_before_start` while preserving the
recorded status. A deferral event
does not establish worker execution or add a native worker charge; allocated
GPU-wall and idle accounting remain unchanged. Result records and the existing
ledger remain authoritative for completion, scientific success, SU and cost.

The default prompt separates approved batch/lease
state from observed active workers. Archived execution-history summaries are
available through detail lookup; they are not inserted as an additional block
into the default evidence view.

See the [dispatch deferral tests](../trex/tests/test_dispatch_deferred_contract.py).

## Dispatch attempt number

`DispatchRecord.attempt` numbers calls to start a worker for one candidate in
the controller's current in-memory retry sequence. Suppose candidate `C1` has
already had two start attempts:

| Event for C1 | Recorded attempt | What happened |
| --- | --- | --- |
| `dispatch_deferred` | `null` | The candidate stayed in the queue. No start was attempted. |
| `started` | `3` | The worker started on the third attempt. |
| `parse_failed` | `3` | Parsing that worker's output failed. This event refers to the same attempt. |

A parse failure copies the attempt number from the attached start record for the
same candidate. If that record or its number is unavailable or invalid, the
writer records `null`. The controller manages retry limits separately.

Archive validation accepts explicit `null` and positive integers. In the HTML
report, `null` appears as "not applicable" for a deferral and "unknown" otherwise.
T-REX writes the key in every row. A row without it reconstructs as a typed
`DispatchRecord` with the default `1`; the raw archive and `report.json` keep the
omission, so that default is not evidence of an observed first attempt.

See the [dispatch event tests](../trex/tests/test_dispatch_attempt_writers.py),
[archive validation tests](../trex/tests/test_dispatch_attempt_validation.py),
and [report tests](../trex/tests/test_dispatch_attempt_presentation.py).

## Launch flags

`LaunchDecision.status` records whether the system selected or rejected a
candidate. To check whether a worker started, follow the matching `launch_id`
to its `DispatchRecord`.

Fallback information belongs to the record for the event being inspected:
`LLMCallRecord.fallback_triggered` describes the model call, and
`SupervisorDecision.fallback_used` describes the Supervisor review. For a
request such as `evaluate_more`, inspect the typed action and the evaluation
queue to see what was requested and admitted.

See the [launch fallback tests](../trex/tests/test_launch_without_fallback.py)
and [evaluation control tests](../trex/tests/test_launch_without_control_flag.py).

## Citation ownership

Always include the owning record when describing either citation field in prose:

| Qualified field | Purpose | Author |
| --- | --- | --- |
| `HypothesisCard.evidence_refs` | Evidence supporting this hypothesis proposal | Planner |
| `CandidateDecision.evidence_refs` | Evidence supporting this candidate review and ranking | Supervisor |

For example, `HypothesisCard.evidence_refs` can cite R12 for a proposed experiment;
`CandidateDecision.evidence_refs` can cite R12 and an already supplied R27 when
comparing that experiment with an alternative. These IDs are illustrative shorthand
for actual references. The lists may overlap or differ. Each records which evidence
was used for its own judgment, rather than automatically copying the other list.

The original evidence is stored once; both fields contain references to it. Inside
either JSON record, the member name remains `evidence_refs`. Qualified names in
instructions describe ownership and are not replacement JSON keys. Displays should
say “hypothesis proposal evidence” or “candidate review evidence” and include the
qualified name. Execution requests retain their own typed `reason_refs` contract.


## Snapshot and selection labels

Read `LaunchDecision.mode` for the selection classification. For example,
`explore` describes an exploratory selection. A system selection can have
`mode: null`. The approved action in the ledger owns `snapshot_id`,
`subject_ref` and `reason_refs`. Use those references to inspect the evidence
available when that action was approved.

The controller writes evidence snapshots with `schema: trex.evidence-snapshot`
and method-card views with `schema: trex.method-card-view`. When projecting the
same snapshot again, it checks the existing content. A changed header causes
the check to fail and leaves the stored snapshot intact. See the
[snapshot and selection tests](../trex/tests/test_selection_label_cleanup.py).
