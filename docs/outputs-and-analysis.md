# Outputs and analysis

Keep the run directory printed during preparation:

```bash
RUN_DIR=/absolute/path/to/prepared-run
TREX_RUN_ARCHIVE="$RUN_DIR/archive"
```

The archive contains the JSONL records; the run directory also contains the frozen
source, inputs and controller logs ([run directory](running.md#run-directory)).
Most JSON documents name their format in `schema`. `trex-analyze schema --json`
describes the archive streams; [file formats](file_formats.md) explains selected
record fields.

## Files to inspect

| File or directory | Contents |
| --- | --- |
| `result_records.jsonl` | Per-output measurements, execution status, ancestry and artifact paths; includes failures and incomplete results |
| `evidence_summaries.jsonl` | Full `EvidenceSummary` at each planning update, including quality, novelty, route cost/yield, pending evaluations and workers |
| `hypothesis_cards.jsonl` | `HypothesisCard` proposals (one record per card) |
| `action_candidates.jsonl` | Concrete candidates, parent links, configuration deltas and build checks |
| `supervisor_decisions.jsonl` | Ranked candidate IDs, typed actions and selection context |
| `llm_call_records.jsonl` | Prompt hashes, model IDs, token use, latency and validation/fallback status; not complete prompt text |
| `launch_decisions.jsonl` | Queue-admission intent and rejection reasons |
| `dispatch_records.jsonl` | Actual starts, temporary deferrals and failures, linked to candidate and launch IDs |
| `panel_selections.jsonl` | Nominated designs and panel checks, when emitted |
| Optional `metric_calibrations.jsonl`, `runtime_buckets.jsonl`, `target_constraints.jsonl`, `route_records.jsonl` | Additional supported record types; not every campaign writes every stream |
| `run_provenance*.json`, `repository_patches/` | Source, target, model, software and run settings |
| `controller_checkpoint.json` | State used for resume |
| `worker_outputs/` | Per-execution logs, progress, receipts and backend outputs; new Complexa native structures and score tables live in each worker's `inference/` directory |
| `complexa_artifacts/` | Checksummed preserved Complexa structures; result records retain native-source paths |
| `llm_call_records.jsonl` → `provider_usage` | CLI version, resolved model, session IDs, retries, cache tokens and API-equivalent cost estimates |
| `llm_inputs/` | Exact saved role messages referenced by hash from call records, including supplied context and dependency re-decision rounds |
| `sequence_tranches.json` | Latest canonical evaluation obligations and `advisory_observations` (queued/running/complete/incomplete), attempts and receipt paths |
| `provider_budget.json` | Reported provider costs, spending allowance and reserved/unresolved attempts; local serving has a separate GPU cost |

JSONL streams append records without overwriting earlier lines. Checkpoints and
cache files instead describe the latest state and can be replaced. A stream is
created on its first append; its absence is not by itself a failed run. Use the analysis
commands for joined views; `trex-analyze schema --json` describes every stream
and its fields without requiring a separate schema document.

## CD45 record examples and joins

These abbreviated objects illustrate the schema; the numbers and identifiers
are synthetic and are not experimental CD45 results. Actual files store each
object on one line and include additional fields. One completed job can append
several `ResultRecord` objects, and a failed job can retain cost with no metrics.

`result_records.jsonl` excerpt:

```json
{
  "result_id": "cd45_eval_example",
  "target_id": "05_CD45",
  "tick_id": "tick_000003",
  "method_family": "structure_refilter",
  "parent_ids": ["candidate_eval_example", "cd45_parent_example"],
  "metrics": {"pLDDT": 92.0, "iPAE": 0.20, "binder_scRMSD": 1.2},
  "gpu_h": 0.10,
  "exit_status": "ok",
  "artifacts": {"pdb_path": "/outputs/example/worker_outputs/eval_example/predicted.pdb"}
}
```

`evidence_summaries.jsonl` excerpt after that result is collected:

```json
{
  "tick_id": "tick_000004",
  "target_id": "05_CD45",
  "state_label": null,
  "strict_count": 1,
  "run_su_count": 1,
  "run_su_count_delta": 1,
  "foldseek_su_status": "ok",
  "foldseek_su_coverage": 1.0,
  "structure_dedup_scope": "binder_chain",
  "recorded_gpu_h_total": 0.4,
  "allocated_worker_gpu_h_total": 0.6,
  "worker_wall_gpu_count": 3
}
```

In this canonical AF2 example, `iPAE: 0.20` is normalized by 31 and corresponds
to 6.2 Å. `binder_scRMSD` is already in Å.

Here `strict_count` counts qualified designs and `run_su_count` counts qualified
structural clusters. The latter requires actual successful clustering; passing
the three metric cutoffs alone does not establish novelty. Missing measurements
remain missing. `recorded_gpu_h_total` aggregates recorded job costs, while
`allocated_worker_gpu_h_total` accounts for elapsed time across worker slots.

Follow `candidate_id` from `action_candidates.jsonl` to launch and dispatch
records. Each entry in `ActionCandidate.hypothesis_refs` identifies an exact
hypothesis row by archive, kind, local ID and row hash.
`ResultRecord.parent_ids` can contain both the spawning candidate ID and an
upstream result ID; match each value to the appropriate stream before joining.
The result's `tick_id` identifies its originating dispatch round when known.
Collection can occur later, so check the summary's own tick when tracing feedback.

Use `trex-analyze trace` to perform these joins, and inspect a complete synthetic
archive by running the [CPU example](../examples/analysis_demo/README.md).

### Reading proposal and execution references

| Field | What it identifies |
| --- | --- |
| `HypothesisCard.evidence_refs` | Evidence the Planner used to motivate the proposal. |
| `HypothesisCard.comparison_refs` | The measurements selected for comparison. Each entry contains a typed `ref` and may include `"primary": true`. |
| `HypothesisCard.proposals[].execution_parent_ref` | The result whose structure this particular proposal would use as input, when a parent is needed. |
| `ActionCandidate.intent_contract.primary_comparison_ref` | The selected comparison carried forward when the proposal becomes a candidate. |

For example, a redesign can consume the structure from one result and use its
canonical evaluation as the baseline. To identify the baseline on a card with
several comparisons, mark its entry in `comparison_refs` with `"primary": true`.
A single comparison is implicitly primary. A proposal to acquire evidence can
have an empty comparison list and describe the measurement in
`requested_observations`. A proposal alone does not authorize a launch.

## Worker idle accounting

The controller records occupied and idle worker slots while it observes the scheduler.
In `archive/scheduler_observations.json`, divide the sum of `idle_by_cause_gpu_h` by
`allocated_observed_gpu_h` to get the idle fraction. For example, 0.3 idle worker
GPU-hours over 2.0 observed worker GPU-hours gives 15%. If the denominator is zero,
the fraction is unavailable. These figures measure slot occupancy; device utilization
within a running job requires separate GPU instrumentation.

`archive/scheduler_intervals.jsonl` records the time bounds, worker GPU-hours, queue counts
and attributed idle cause per interval. For an `awaiting_llm` interval, inspect the
queue counts and the preceding Supervisor actions to see whether approved work was available.
Use `allocated_worker_gpu_h_total` from the final readout as the SU throughput denominator.

## Monitor and validate

```bash
trex status "$TREX_RUN_ARCHIVE"
trex report "$RUN_DIR"
# Optional explicit destination:
trex report "$RUN_DIR" /absolute/path/to/new-report-directory
trex-analyze validate --archive-root "$TREX_RUN_ARCHIVE"
trex-analyze summary --archive-root "$TREX_RUN_ARCHIVE"
trex-analyze trace --archive-root "$TREX_RUN_ARCHIVE" --limit 10
```

Add `--json` to the analysis commands for machine-readable output. Validation
checks archive consistency; it does not establish a completed molecular run.
The trace joins recent evidence, proposals, selection and worker execution.
A queued or approved job is not necessarily a started job.

Open the generated `index.html` for canonical progress, method cost/credit,
bottlenecks and the model's recorded reasons, input provenance and execution links.
Without an explicit destination, a prepared run (or its `archive/`) writes a fresh
`<run>/reports/<capture-id>/index.html` and `report.json`. A standalone archive with
another name uses sibling `<archive-name>-reports/`. An explicit destination must
be fresh and outside the archive. Use `--tick` for a recorded decision. This needs
no model call, GPU inference or archive changes.

The execution file table links recorded dispatches to outputs, logs, progress,
receipts, retained checkpoints and result artifacts. Results join through exact
worker keys; repeated executions of the same candidate are not interchangeable.
A missing selection reference is distinct from independently recorded worker
results. Unassigned results remain visible. File references distinguish absent
files, unrecorded paths and unresolved identities. File presence proves no success.
Recorded hashes are displayed without rehashing every native artifact. Links are
relative to the report and require filesystem access to the referenced files.
Reports are captured views, not continuously updated transactional dashboards.

### Inspect optional observations

Fast/Full/Boltz-2/Protenix observations are separate from canonical AF2 obligations.
Inspect the existing ledger from any controller/reader Python environment:

```bash
python - "$TREX_RUN_ARCHIVE/sequence_tranches.json" <<'PY'
import json, sys
from pathlib import Path
state = json.loads(Path(sys.argv[1]).read_text())
for oid, obs in state.get('advisory_observations', {}).items():
    print(oid, obs['protocol_id'], obs['frozen_input'].get('sample_models'),
          obs['status'], 'failure:', obs.get('failure_reason'),
          'receipt:', obs.get('receipt'))
PY
```

`queued` and `running` have no completed result yet. `complete` supplies a
receipt path/hash; inspect that JSON for the native confidence and pose/contact
diagnostics. `incomplete` retains the attempt/failure reason rather than a fabricated
score. Campaigns run no automatic observations by default; configured Fast, Full,
Mini, Protenix and Boltz-2 samples are optional requests of the LLM. A campaign that
opts in to `execution.automatic_observation` (for example Fast seed 0 plus
Protenix-v2 seed 101 for a representative of each new SU cluster) is bounded by its
numeric cap, the whole campaign budget and deadline, and exact-work reuse.

Protenix retains all five native poses for one model/seed ensemble; this is one
molecule observation, not five canonical successes. Scores retain the predictor's
native definitions and scopes; AF2 cutoffs do not apply to them. Preserve the
ledger-linked receipt files and their referenced structures when archiving or
sharing results.

## Export ranked structures and measurements

The command infers the recorded target ID:

```bash
trex export "$RUN_DIR" --n 100 \
  --foldseek-binary /path/to/foldseek --mmseqs-binary /path/to/mmseqs
```

The export is written beside the archive (default `<archive>_best100_export/`)
and contains `manifest.csv`, `manifest.json` and copied structures in `pdbs/`.
It ranks every strict success by a strict-margin score (`production_quality`)
and keeps the top N, so near-duplicate structures can appear. The manifest
columns are listed below;
`iptm` is the canonical AF2 ipTM, while `ipTM` comes from the older AF2 refold
scoring path. The export contains up to 100 designs that pass the campaign's
canonical SU rule with accessible structures; it may contain structural
duplicates, and its distinct structure count is reported only from a successful
Foldseek pass (at the run's recorded SU TM). It does not produce a FASTA file. Use
a new output directory for another export, or `--overwrite`. The AF2 input SHA-256
and seed columns come from the verified report linked by the result; unavailable
or unverifiable values are recorded as unknown. The standalone `trex-export`
command (`--archive-root`, `--target-id`) accepts the same settings plus
`--su-tm-score`, `--sequence-identity` and `--sequence-coverage`.

Manifest columns:

| Column | Meaning |
|---|---|
| `rank`, `result_id`, `target_id` | Rank and identifiers |
| `method_family`, `generating_family` | Evaluating family and the method that generated the design |
| `binder_sequence`, `molecule_key`, `sequence_status` | Binder sequence, checked against the recorded molecule key |
| `production_quality` | Ranking score |
| `pLDDT`, `iPAE`, `binder_scRMSD` | Canonical strict metrics ([definitions](definitions.md#strict-success)) |
| `iptm` | ipTM of the canonical AF2 evaluation |
| `ipTM`, `min_ipae`, `avg_ipsae`, `interface_contact_loss` | Additional values when recorded; `ipTM` comes from the older AF2 refold scoring path, not from the canonical evaluation |
| `structure_bin`, `strict_sequence_cluster_id` | Foldseek structure cluster and MMseqs2 sequence cluster (only from a successful clustering pass) |
| `binder_chain`, `target_chains`, `output_chain_identity` | Chain roles in the exported structure |
| `campaign_scoring_protocol`, `scoring_protocol_id`, `scoring_protocol_status`, `scoring_protocol_sha256`, `scoring_input_sha256`, `scoring_seed` | Evaluation provenance |
| `src_pdb`, `dst_pdb` | Source structure and exported copy |

`--no-dedup` skips clustering; `--out-dir` and `--overwrite` control the destination.

Structure lookup uses the exact file recorded by the result. A missing file is unavailable for structure-dependent work. Directory contents do not supply a replacement for it.

Archive artifact paths can be absolute. Moving only the JSONL files does not
move or repair those references. Export before removing the original worker
outputs; share the complete export directory. In particular, copying only the
archive does not copy worker outputs stored outside the archive directory. Follow the
`artifacts` paths in each result when preserving a complete raw campaign.

## Select a diverse panel

With Foldseek and MMseqs2 installed (the paths from your installation profile):

```bash
trex-panel --archive-root "$TREX_RUN_ARCHIVE" --target-id 05_CD45 \
  --panel-size 8 --foldseek-binary /path/to/foldseek \
  --mmseqs-binary /path/to/mmseqs --su-tm-score 0.60 \
  --collapse-tm-score 0.80 --sequence-identity 0.90 --sequence-coverage 0.80 \
  > panel.json
```

`trex-panel` selects at most one design per structure cluster. Panel selection runs only when requested. It can inspect a running, paused or
completed archive. Use `--append` to save the `PanelSelection` in the archive.
It recomputes clustering and returns panel-selection JSON; it does not copy
structures. Its 0.80 whole-archive collapse setting is separate from the 0.60 SU
threshold. Neither a limited panel nor a best-N export is the campaign SU count.

## Interpret the results

A qualified design passes all three required measurements; an SU is a
structurally distinct qualified design under binder-chain Foldseek clustering.
Missing measurements are not measured failures or zeros.
`trex-analyze summary` reads the latest recorded evidence; it does not rerun
qualification or clustering over every archived result. Its throughput uses
measured worker-wall GPU-hours. The reported campaign SU is `$RUN_DIR/final_su.json`,
written by `trex readout --run "$RUN_DIR"` ([fields](../README.md#final-su-final_sujson)).
Check for `final_at_cutoff` before using the count as final.

In summary JSON, `llm_usage.calls` counts parsed archive records, which can
include skipped decisions and deterministic guard records. It is not an API
invocation count. Token totals sum recorded values; missing tokens cannot
establish zero usage.

New structure-bearing results store verified binder/target output roles in
`artifacts.output_chain_map` and `bins.output_chain_identity`. Unresolved
identities cannot receive SU credit or enter a production panel/export.
Do not infer the output binder chain from the input chain label.

Keep the complete campaign directory and its referenced files when archiving a
run. The provenance files record the actual software, input and model identities;
a seed alone does not capture asynchronous execution or guarantee identical outputs.
