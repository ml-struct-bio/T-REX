# Preparing and running a campaign

A campaign runs in four steps, all from a T-REX checkout with the controller
environment active:

```bash
trex campaign profile --config "$STUDY_DIR/campaign.yaml"      # check inputs, print target identity
trex prepare --config ... --runtime-registry ... ...           # write and verify a run directory
sbatch "$RUN_DIR/launch.sbatch"                                # run the campaign
trex readout --run "$RUN_DIR"                                  # final SU on CPU after the job ends
```

The [first run](first_run.md) shows a
complete example. This page is the reference for `trex prepare`, the runtime
registry, the run directory and the controller settings.

## Common points

- `--config`, `--runtime-registry`, `--installation-profile`, `--run-id`, either
  `--runs-root` or `--run-root`, and the Slurm values `--provider-max-attempts`,
  `--cpus-per-task`, `--mem-gb`, `--account`, `--partition` are required. Worker GPUs,
  the LLM GPU, wall time and seed come from `campaign.yaml` unless given on the
  command line; the worker GPU-hour budget defaults to workers × wall time.
- The run directory must not exist; prepare never overwrites a run.
- The installation profile holds only installation paths; prepare rejects keys
  that it sets itself.
- `--certify` additionally requires qualification receipts and `trex approve
  --run "$RUN_DIR" --reviewer ID` before launch. Ordinary runs do not need it.

## `trex prepare`

| Argument | Required | Meaning |
|---|---|---|
| `--config PATH` | yes | Campaign YAML (`schema: trex.campaign`) |
| `--runtime-registry PATH` (alias `--receipts`) | yes | [Runtime registry](#runtime-registry) |
| `--installation-profile PATH` | yes | [Installation profile](#installation-profile) |
| `--run-id ID` | yes | 3–96 characters `[A-Za-z0-9_.-]`, starting with a letter or digit; the run directory name |
| `--runs-root DIR` or `--run-root DIR` | one of them | Parent of the run directory, or the run directory itself (must end in the run ID). Must be the campaign's `run.archive_root` unless `--dry-run` |
| `--provider-max-attempts N` | yes | Maximum number of LLM call attempts for the run |
| `--cpus-per-task N` | yes | Slurm CPUs; at least the number of worker GPUs |
| `--mem-gb N` | yes | Slurm memory in GB |
| `--account`, `--partition` | yes | Slurm account and partition |
| `--gpu-type TYPE` | no (default `h100`) | GPU type in `--gres=gpu:TYPE:N` |
| `--worker-gpus 0,1,...`, `--llm-gpu`, `--max-wall-h`, `--seed` | no | Override `run.worker_gpus`, `run.llm_gpu`, `run.max_wall_hours`, `run.seed` |
| `--worker-budget-gpu-h X` | no | GPU-hour ceiling; default and maximum: workers × wall hours |
| `--l-attempt-cap-s X` | no | Override the canonical evaluation attempt cap of the template |
| `--require-method FAMILY` | no, repeatable | Fail unless this method is selected |
| `--python PATH` | no | Controller interpreter recorded for the run (default: the Python running prepare) |
| `--allow-dirty-checkout` | no | Accept uncommitted changes in the checkout (the copy records every file) |
| `--dry-run` | no | Allow a scratch run directory outside `run.archive_root` |
| `--certify` | no | [Optional certification](#optional-certification) |

Prepare never submits a job and never overwrites an existing run directory. It
copies the checkout's Git-visible files into `RUN_DIR/source`, resolves the
campaign, checks the target structure, residue map and context, selects every
enabled method that has a valid execution contract, writes the run directory and
verifies it with the copied code. It prints a JSON summary and exits 0 with
`"status": "prepared"`. Methods without a valid contract are listed under
`unavailable` with the reason; prepare fails if no core method remains. If prepare
fails before it creates the run directory (invalid arguments, configuration, target or
registry errors, run-owned installation-profile keys, a long `TMPDIR`, a dirty
checkout), it prints `trex: <reason>` and exits with code 2 without a report. A later
failure writes `prepare_report.json` with the `fatal` reasons and renames the
launch and configuration files to `*.failed`, so nothing launchable remains.

## Runtime registry

A JSON file with `"schema": "trex.receipt-registry.v1"` (a fixed
identifier). [examples/publication_campaign/runtime_registry.json](../examples/publication_campaign/runtime_registry.json)
is a working example for the built-in generators. Allowed top-level keys:

| Key | Used for | Content |
|---|---|---|
| `methods` | all runs | One entry per method family: `{"execution_contract": {...}}` |
| `observations` | optional observations | One entry per protocol ID: `{"execution_contract": {...}, "config": {...}}` |
| `methods_runtime` | required as soon as a plugin method or plugin observation is selected | `{"path": ABSOLUTE_PATH, "sha256": HEX}` of a JSON file `{"methods": {family: {...}}}` with the native runtime of each plugin that reads one (see the plugin READMEs) |
| `evaluator` | optional | `canary_input`: `{path, file_sha256, reference_path, reference_sha256, chain_map}` of a known input used to re-check the evaluator after an outage |
| `notes` | optional | Free text |
| `proton` | Proton-PottsMPNN runs | `runtime_manifest` and `python`, each `{path, sha256}`, and an optional `ph_p1_qualification` receipt (`{path, sha256}`). Without `runtime_manifest` and `python` the family is unavailable. The campaign template also needs an `optional.proton` section ([optional optimizers](goals.md#optional-optimizers)) |
| `campaign`, `target_structure_sha256`, `acceptance`, `llm_provider` | `--certify` | Qualification records |

Entries for methods that are not enabled are not used, but an unknown family name
is an error. All referenced files must be given by absolute path and are
hash-checked.

An **execution contract** declares what the controller may ask of a method. Prepare
never guesses a missing field:

| Field | Content |
|---|---|
| `native_parameters` | Parameter → rule: `{"type": "integer", "minimum": a, "maximum": b}`, `{"minimum": a, "maximum": b}` for real values, or `{"enum": [...]}`. Optional `"required": true`. Each rule must lie inside the method's declared native API; the LLM can only choose values inside these ranges |
| `output_bound_semantics` | `{"kind": "bounded_initial_tranche", "initial_unique_limit": n}` reserves the campaign’s `evaluation_tranche_size`; `n` (1–16) records the declared limit. `{"kind": "qualified_exact_parameter_bound", "parameter": "<count parameter>", "default": n}` also bounds the reservation by the method’s output count: the explicit value of that parameter, else the integer `default`. For PXDesign, both the raw sample count and `return_topk` bound it. |
| `control_support` | `{"stop": bool, "extend_current_process_lease": bool, "checkpoint_resume": bool, "change_running_sample_count": bool}`: which Supervisor controls the running job supports |
| `length_domain` | `{"minimum": a, "maximum": b}` binder lengths the method accepts; must overlap `execution.binder_length_limits`. Required for generators that need one. For a method that takes one exact binder length (PXDesign, ESMFold2-design), prepare checks only this domain; the exact length is enforced at dispatch (`trex/length_policy.py`), which refuses a launch without one integer `binder_length` inside the domains |

When the Planner omits an optional setting, a single value fixed by the campaign
takes precedence. Otherwise the worker uses its default if the contract allows it.
For example, a worker with a default of 60 steps uses 40 under `{"enum": [40]}`.
Under `{"enum": [40, 80]}` the Planner must choose. Under `{"enum": [40, 60, 80]}`
omission uses 60. If a narrowed domain has several choices and the method has
no declared default, the Planner must also choose explicitly. For methods that
require one binder length, the candidate builder resolves a proposed range or an
omitted length to one integer and records it before dispatch.

## Installation profile

A bash file of `KEY=value` lines (`set -a; source`) with paths to installed tools,
for example [installation.env.example](../examples/publication_campaign/installation.env.example).
`trex setup` writes one with the backend paths it installed as `installation.env` in
the checkout ([installation](installation.md#installation-profile)).
Prepare evaluates it once and freezes the values in `RUN_DIR/installation.env`.

- Built-in methods and evaluation: `TREX_COMPLEXA_REPO`, `TREX_COMPLEXA_PYTHON`,
  `TREX_LEGACY_COMPLEXA_REPO` (the checkout providing ColabDesign, ProteinMPNN and
  the AF2 parameters; the same Complexa checkout after `trex setup`),
  `TREX_FOLDSEEK_BIN`, `TREX_MMSEQS_BIN`.
- Claude: `TREX_CLAUDE_BINARY`; optional `TREX_CLAUDE_PROXY_MODULE` (an environment
  module that `launch.sbatch` loads for network access) and `TREX_CLAUDE_TOKEN_FILE`.
- Plugins: the installation-profile keys a plugin README lists (for example
  `TREX_BINDCRAFT2_*`). Plugin native runtimes go in the registry's `methods_runtime`
  file, not in the profile.
- `TMPDIR`: at most 73 characters. Without it, the run uses `RUN_DIR/tmp`, which
  must then be at most 73 characters long.

Prepare rejects keys that it sets itself or that belong to the campaign file, for
example `PYTHONPATH`, `TREX_REPO_ROOT`, `TREX_BACKEND_PLUGINS`, `TREX_METHODS_RUNTIME`,
`TREX_CONTROLLER_PYTHON`, `TREX_WORKER_GPUS`, `TREX_ENABLED_FAMILIES`,
`TREX_LLM_PROFILE`, `TREX_MAX_WALL_H`.

## Run directory

| Path | Content |
|---|---|
| `source/`, `source_manifest.json`, `runtime_closure.json` | Frozen copy of the checkout and its file hashes |
| `campaign.yaml`, `controller_config.json`, `activation.json` | Resolved campaign and controller configuration used by the run |
| `run_manifest.json`, `prepare_report.json` | Inputs, hashes, selected and unavailable methods, launch values |
| `resolved_campaign_definition.json`, `resolved_methods.json` | Resolved definition and method catalog |
| `target_constraint.json`, `target_profile.json`, `target_context.json`, `target_residue_map.tsv` | Frozen target inputs |
| `installation.env`, `installation.source.env`, `runtime.env`, `runtime_executables.json` | Frozen installation values and the bound executables (with hashes) |
| `native_inputs/` | Generated native inputs, such as the Complexa target configuration |
| `launch.sbatch` | The campaign job |
| `post_drain.sbatch`, `methods_runtime.json` (when the registry names one), `observation_protocols.json`, `proton_config.json`, `operational_values.json`, `controller_config.draft.json`, `activation.draft.json` | Further files written by prepare; `run_manifest.json` lists them under `files` |
| `approval.json` | Written by `trex approve` ([optional certification](#optional-certification)) |
| `logs/controller-<jobid>.log`, `logs/controller_restarts.log` | Controller output and restart decisions |
| `archive/` | All campaign records ([outputs and analysis](outputs-and-analysis.md)) |
| `final_su.json` | Written by `trex readout` |
| `reports/` | Written by `trex report` |

`launch.sbatch` verifies the frozen run, then runs `trex design` from `source/`. If
the controller crashes, it is restarted up to 5 times, 120 s apart, while more than
1200 s of the allocation would remain after the 120 s back-off (`CONTROLLER_MAX_RESTARTS`,
`CONTROLLER_RESTART_BACKOFF_S`, `CONTROLLER_RESTART_MIN_LEFT_S`); a controller that ran
at least an hour before crashing starts a fresh count (`CONTROLLER_RESTART_RESET_S`). An
intentional end, a stop signal, a context-integrity stop (exit 3) or a crash after a new
LLM authentication or context stop record is not restarted. A run
that starts its own local LLM server (`llm.server`) is not restarted after a SIGKILL
or SIGSEGV (exit code 137 or 139), because the orphaned server keeps its port.
`post_drain.sbatch` is not used for these runs: it only reports that no separate GPU
drain is authorized; resubmit `launch.sbatch` to continue the same campaign, or read
out on CPU. Do not edit files in a prepared run; prepare a new run instead.

## Optional certification

`trex prepare --certify` additionally requires qualification records in the
registry: method qualification receipts (`methods.<family>` as `{path, sha256}`,
written by `trex campaign method-receipt`), the canonical evaluator preflight report
(`evaluator.preflight_report`), acceptance receipts (`acceptance` with kinds
`af2_refold`, `tranche_restart`, `de_novo_feedback`) and an LLM provider receipt
(`llm_provider`). A complete but unapproved run has status `draft_blocked` (exit
code 3) or `prepared`; `trex approve --run "$RUN_DIR" --reviewer ID [--note TEXT]`
re-validates it and writes the approval that `launch.sbatch` then requires. Runs
prepared without `--certify` need no approval.

## Controller settings

The controller configuration in `RUN_DIR/controller_config.json` holds the options
below. In a campaign prepared from `common.template.json`, the template sets
`evaluator_outage_consecutive_failures` (2 in the example),
`execution.evaluator_canary` in the campaign YAML sets `evaluator_canary`, `execution.evaluation_reservation` selects the
evaluation reservation policy, the
`proton.*` keys apply only with Proton-PottsMPNN configured, and the other options
keep their defaults.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `evaluator_outage_consecutive_failures` | integer 1..1024 | `1` | Consecutive evaluator-wide failures of canonical AF2 after which new generation stops until an evaluation succeeds again |
| `evaluator_canary` | `{min_interval_s ≥ 60, max_per_outage}` | `min_interval_s = max(600, attempt cap)` | While the evaluator is marked unhealthy, one accounting-only evaluation of the registry's canary input runs at a time; a verified result restores health |
| `zero_approval_replan_after_s` | number > 0 | `600` | After a planning round that approved nothing, the next round waits for a relevant state change or this many seconds |
| `planning_mode` | `async` or `sync` | `async` | `async`: LLM calls run in the background while workers keep being collected and dispatched; at most one decision is in flight |
| `evaluation_reservation` | `cap` or `measured` | `cap` | Reserve the per-attempt cap for canonical evaluation. The experimental measured policy prices core evaluations from this run’s observed costs. See [File formats](file_formats.md). |
| `recent_window_h` | number > 0 (hours) | `1.5` | Wall-time window for "recent" evidence (new SU, recent rates, near misses) shown to the LLMs |
| `context_budget_kb` | number > 0 (KB) | `100` | Byte target of the dynamic LLM context per call; the whole-request limit still applies |
| `proton.release_unused_if_no_eligible_parent_after_gpu_h` | number ≥ 0 | not released | Return unused Proton GPU reservation after this many spent worker GPU-hours when no eligible parent exists |
| `proton.release_on_lane_unavailable_after_s` | number ≥ 0 (s) | not released | Return unused Proton reservation after the Proton tool has been recoverably unavailable this long |
| `proton.release_on_lane_unavailable_max_gap_s` | number > 0 (s) | previous value / 4 | Maximum gap between two observations of that unavailability before the timer restarts |

The publication example sets `execution.evaluation_tranche_size: 1` and uses the cap policy.
With a 180-second cap, the first evaluation and its single retry together reserve
0.10 worker GPU-h per generation launch, in addition to the generation lease.
A separate YAML that omits the tranche size uses the parser default of 16 sequences.
For a Supervisor-directed evaluation tail, set `execution.evaluation_tranche_size: 8`
and `execution.evaluation_tail_policy: supervisor`. The controller queues the first
eight distinct eligible sequences per batch as they arrive (fewer if fewer exist).
Free workers take these evaluations while planning can run in parallel. Later
sequences require an explicit `evaluate_more` decision. Approved standby work can
start when the queue drains. The allocation deadline and shared budget still apply.
With the default `automatic` tail policy, further unique sequences can be evaluated with remaining budget.
When the full tail cannot fit, idle workers can evaluate a smaller affordable subset
after the first evaluation completes. Only evaluated sequences can earn SU.

Both roles see the free worker count in `task_context.idle_worker_gpus`. During
asynchronous planning, `standby_requested` estimates how many additional workers
may become available. Standby is capped at twice the GPU worker count. With
standby, both roles also see `capacity_until_next_decision`. It gives the
expected seconds until the next decision (the median of the last ten intervals
between planning-decision starts, null before three intervals), the worker GPU
count, the idle worker GPUs, and the GPU-minutes that running and queued work
covers until then (`covered_gpu_min`, from remaining leases and attempt caps) or
leaves free (`free_gpu_min`). The values come from the controller's own records
and are null when unknown. The archive retains builder-passed proposals. The structural
campaign keeps runnable proposals across decisions, using each candidate's own
budget and lease. When a worker frees up, the controller first dispatches admitted
evaluations and queued launches. It then takes an explicit `continue` ahead of a
ranked proposal with a startup grant. Within each group it uses the latest
decision first and then the Supervisor's global rank. A candidate awaiting a rank
or grant remains in the archive. A temporary evaluation barrier preserves the
waiting offers. When it clears, the controller rechecks admission before launch.

When that queue is exhausted, the controller may repeat the generating setup
behind the most recent confirmed new SU once. It uses the same method, settings
and execution parent, a fresh candidate ID, and a fresh reservation at the
original generation cap plus the first canonical AF2 evaluation (the original initial
round quota with Supervisor-directed tails). Existing retry,
allocation and stop rules apply. The ledger identifies the source result and the
controller's reason for the new job. The next decision sees the running batch
and can leave it running, extend its lease or stop it.

While a decision is being made, if nothing is queued and no standby offer can start,
each remaining free worker can take one idle fill per pass. An idle fill copies a generation setup (method,
settings and execution parent) behind a confirmed new SU published in the last two
hours. Setups with the fewest controller copies go first. Among them, the highest
SU per generation GPU-hour goes first: the SU founders of the setup and its copies
divided by their charged generation GPU-hours. A tie goes to the newest founder.
A setup gets four controller copies, the SU repeat included, plus four more for
every confirmed new SU founder that one of its copies found, and none after a stop
request on the setup. The funding, the blocks and the next
decision's controls are those of the SU repeat.
The ledger records `idle_fill` with the origin result ID, the reason and the
setup's founders and GPU-hours. If there is no eligible setup or the budget cannot
cover the new reservation, the controller can run available evaluation backfill or
wait for the next decision.

**First lease of an unproven family.** Under the shared decision rules
(`structural_campaign`), a launch the Supervisor approves for a GPU method family that
has no strict success yet in the run is admitted exactly as requested and then shortened
to at most 0.5 native GPU-hours (or, if an earlier launch of that family in this run
produced finals, the smallest GPU-hours one of them was charged) with its first review at
most 15 minutes later. More time needs an `extend` at that review. A shortened launch is
not ended before its first final: if it has none 10 minutes before the shortened cap, the
controller returns its cap, once, to the approved GPU-hours (if the budget covers it;
`first_lease_extension` in the ledger). Controller copies, CPU-native work and families
with a strict success are not shortened, and a copy of a shortened launch gets the
approved GPU-hours. For example, a first BindCraft2 launch granted 1.5 GPU-hours with a
one-hour review runs with 0.5 GPU-hours and is reviewed after 15 minutes; if it has no
final after 20 minutes, it may run to 1.5 GPU-hours.

**Family comparison.** Both roles see `evidence.family_comparison`: for every enabled
family the recorded GPU-hours, evaluated designs, strict rows, owned SU, SU per GPU-hour
with a two-sided 90% Poisson interval, and a label. The best family is the one with at
least one SU and 0.1 recorded GPU-hours whose interval has the highest lower bound. A family
is `below_best` when its interval's upper bound is under that lower bound, `measured` when it
has an SU, and otherwise `not_ruled_out`. For example, 0 SU from 16 evaluated designs over
0.11 GPU-hours (0 to 27 SU per GPU-hour) is `not_ruled_out` next to a best family with 25 SU
over 9.29 GPU-hours (lower bound 1.87); 0 SU over 40 GPU-hours (at most 0.075) is
`below_best`. A running launch under review also shows its strict successes so far and its
family's row.
See [worker idle accounting](outputs-and-analysis.md#worker-idle-accounting).

## Operator commands

`scripts/tranche_operator.py --archive-root RUN_DIR/archive COMMAND` acts on a run's
budget ledger and writes an operator receipt into the archive:

- `status`: ledger state as JSON.
- `stop-generation --note TEXT`: stop new generation; admitted evaluations and
  observations still finish.
- `ack-overrun --key KEY | --all --note TEXT`: acknowledge a job that exceeded its
  GPU-hour lease. Needed only with `execution.lease_overrun_policy:
  operator_acknowledgement`, where new generation waits for this acknowledgement; the
  default `budget_only` charges the overrun to the budget without blocking.
- `reset-canary --note TEXT`: allow further evaluator canaries after the limit was reached.

Run `python scripts/tranche_operator.py --help` for the remaining commands.

## Monitor and stop

These commands run on CPU during or after a campaign. They read the archive.
The report command also writes an HTML and JSON snapshot.

```bash
squeue -u "$USER"                                  # is the job running?
trex status "$RUN_DIR"                             # progress and archive integrity
trex report "$RUN_DIR"                             # HTML + JSON report in $RUN_DIR/reports/<capture>/
trex-analyze summary --archive-root "$RUN_DIR/archive" --json
trex-analyze trace --archive-root "$RUN_DIR/archive" --limit 10
tail -n 60 "$RUN_DIR"/logs/controller-*.log
```

`trex report RUN_DIR [OUTPUT_DIR] [--tick TICK_ID]` writes `index.html` and
`report.json` into a new directory outside the archive: recorded progress, method
costs, the LLM decisions with their cited evidence and stated reasons, dispatches,
outcomes and LLM usage. Rerun it to refresh; without `OUTPUT_DIR` each call writes a new directory. Copy the
folder to your workstation if the cluster has no browser.

| What you see | What it means |
|---|---|
| Job `PENDING` | Waiting for Slurm resources; the controller has not started. |
| No archive yet | Startup is still running; check the controller log. |
| `PARTIAL ARCHIVE` in a report | A JSONL line is truncated or malformed; counts cover readable records only. The archive is never repaired in place. |
| Exit code 4 at startup | Configuration or binding error; fix it and prepare a new run. |
| `llm_auth_stop_*.json` or `llm_context_stop_*.json` in the archive | LLM authentication or an oversized context failed repeatedly; planning pauses and is retried with a growing delay while approved work keeps running (`planning_fault.json`). Check the login and the controller log. |
| `context_integrity_stop.json` in the archive, controller exit 3 | Planning stopped because the evidence view was inconsistent; admitted evaluations drain and the controller is not restarted. |
| `planning_fault.json` in the archive | Planning has failed repeatedly; approved work keeps running and planning is retried with a growing delay (up to 15 minutes). |
| Job exit 2 with `launch verification failed` in `logs/controller_restarts.log` | The launch check failed (for example a changed or missing pinned executable, or an unavailable backend or model); the controller was not started. The log line gives the reason. |
| A queued observation or evaluation | Admitted but not finished; missing measurements are not zeros. |

To stop generating new designs while letting admitted evaluations and observations
finish (run from the checkout; the controller then ends once they are done):

```bash
python scripts/tranche_operator.py --archive-root "$RUN_DIR/archive" \
  stop-generation --note "reason"
```

To stop immediately, `scancel` the job; the controller handles SIGTERM and records
its state. Before the GPU-hour budget is used up, this pauses the run: resubmitting
the same `launch.sbatch` resumes it, and a readout of a paused run is always
`provisional_cutoff`. In both cases run `trex readout` afterwards.

## All commands

| Command | Description |
|---|---|
| `trex setup` | Install pinned backends, environments, tools, checkpoints and profiles |
| `trex campaign profile` | Check a campaign's inputs and print the target identity |
| `trex prepare` | Write and verify a source-frozen run directory with its `launch.sbatch` |
| `trex approve` | Review and activate a prepared run (only with `trex prepare --certify`) |
| `trex design` | Run a prepared campaign inside the current GPU allocation |
| `trex status` | Summarize progress and archive integrity |
| `trex report` | Write a read-only HTML and JSON report of a run |
| `trex readout` | Final SU on CPU after the allocation ends (`final_su.json`) |
| `trex export` | Write a ranked manifest and copy selected structures |
| `trex campaign show`, `preflight`, `status` | Show the effective controller input, validate it, summarize records |
| `trex task` | Profile-driven evidence and portfolio review |
| `trex-analyze` | Validate, summarize, trace and describe an archive (`validate`, `summary`, `trace`, `schema`) |
| `trex-validate` | Installation and target checks without GPU or LLM |
| `trex-export` | Standalone best-N export |
| `trex-panel` | Select a structurally diverse panel |
| `trex-provenance` | Reproducibility metadata of a run |
| `trex-target` | Resolve, inspect and scaffold target inputs |
| `trex-target-diagnostics` | Sequence-bound structural diagnostics |
| `trex-backend` | Inspect and scaffold method plugins |
| `trex-methods` | Check a method family's preflight or prepare an inspectable worker command |
| `trex-assess` | Read-only candidate assessment |
| `trex-controller` | Run an asynchronous design campaign for one target |

Run `trex --help` or `<command> --help` for all options.
