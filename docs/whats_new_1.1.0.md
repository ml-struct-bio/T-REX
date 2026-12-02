# What's new in 1.1.0

## What changed since v1.0.0

v1.0.0 is the version used for the T-REX paper and stays available as the Git tag
`v1.0.0` (`git clone --branch v1.0.0 https://github.com/ml-struct-bio/T-REX.git`).
v1.1 keeps the objective (SU per worker GPU-hour) and the default strict-success
cutoff values. It changes how a campaign is prepared, run, evaluated and read out:

- **Prepared runs.** `trex prepare` checks the target files and method contracts,
  copies the source and freezes every input into a run directory, which you launch
  with `sbatch RUN_DIR/launch.sbatch`. To change anything, prepare a new run.
- **LLM controller.** The Planner and Supervisor run on Claude through the Claude Code
  CLI (no LLM GPU; every GPU is a design worker) or on a local Qwen3.6-27B-FP8 server,
  selected with one `llm.profile`. The Supervisor issues typed actions (`continue`,
  `extend`, `stop`, `evaluate_more`), each checked against the GPU-hour budget before
  it is committed.
- **Methods and plugins.** Built in: the four Proteina-Complexa search modes,
  ProteinMPNN redesign and canonical AF2 evaluation. BindCraft2, RFD4-Proteina,
  PXDesign, ESMFold2, RFdiffusion3, GuideFlip and Protenix are optional plugins under
  `plugins/`; `trex-backend init --package` starts a new one
  ([adding methods](adding_methods.md)).
- **One evaluation protocol.** Designs admitted for evaluation, from every method
  (Complexa included), are re-predicted with one canonical AF2 protocol, and only
  that evaluation counts toward strict success. `binder_scRMSD` is now measured after
  superposing the binder onto itself; v1.0.0 used ColabDesign's RMSD after
  superposing the target, which is never smaller for the same prediction. SU counts
  from v1.1 are therefore not directly comparable with those reported for v1.0.0.
- **Results.** `trex readout` reclusters all strict successes after a run and writes
  `final_su.json` (SU, SU per worker GPU-hour, a TM-score sweep and a final or
  provisional status). `trex report` writes an HTML/JSON snapshot of a run, and the
  prompts a run sent are saved in its archive.
- **Targets and goals.** A campaign names its own target files (structure,
  constraints, residue map, target context with the exact sequence). Optional
  secondary goals (for example affinity or pH dependence), goal tools and
  cross-model predictions guide the LLMs but never change strict success or SU.
- **Scheduling.** While the LLMs deliberate, free workers can start queued AF2
  evaluations and design launches that were already approved; when that queue is
  empty, the controller can repeat the setup behind the most recent new SU once and,
  while a decision is being made, fill free workers with copies of setups that
  produced a new SU in the last two hours. The LLMs see the worker capacity expected
  until the next decision, and standby offers are capped at twice the worker count.
  The Foldseek clustering that runs before each decision and the structural-root
  clustering run in parallel, each with up to 8 threads (half of the CPUs). If
  planning fails repeatedly, approved work keeps running, planning is retried with a
  growing delay (up to 15 minutes) and the run records `planning_fault.json`.
- **Installation.** `trex setup` installs one design environment (Complexa, AF2,
  ProteinMPNN) and the LLM serving environment, and writes `installation.env` for
  `trex prepare`.

## How the agent framework changed

**Decision loop**

- **Asynchronous planning.** v1.0.0 called the Planner and Supervisor synchronously in the
  controller loop; v1.1.0 runs one LLM decision at a time in the background while results
  are collected and approved work is dispatched.
- **No warm start.** v1.0.0 opened every campaign with fixed seed jobs (Complexa beam, BoltzGen,
  BindCraft) and later added rule-based candidates; in v1.1.0 new design setups come only from
  the Planner's hypothesis cards.
- **The Supervisor starts and controls jobs.** In v1.0.0 the Supervisor advised and code chose
  the starts; in v1.1.0 design jobs start on the Supervisor's `continue` (or a startup grant),
  `extend` and `stop` control running jobs, and `evaluate_more` requests more evaluation.
- **A failed decision authorizes nothing.** v1.0.0 fell back to rule-based allocation after an
  invalid LLM output; in v1.1.0 a failed or abstaining decision starts no new work, while
  approved jobs and evaluations finish. Campaigns no longer run the optional Critic.

**Planner and Supervisor**

- **Simpler hypothesis cards.** v1.0.0 cards carried R/E/X weights, predicted metric changes and
  an automatic supported/contradicted/retired lifecycle; v1.1.0 cards hold an intent, a free-text
  description, cited evidence and concrete method, settings and parent proposals. The R/E/X
  choice moves to the Supervisor (next item).
- **R/E/X decisions without quotas.** Every start is still a rescue, explore or exploit (R/E/X)
  decision. v1.0.0's Supervisor returned an R/E/X mixture with per-mode and global ranks, which a
  deterministic selector turned into starts; v1.1.0's Supervisor assigns each candidate its R/E/X
  mode and ranks all candidates in one list, and starts follow that ranking with no mixture or
  per-mode quota.
- **Leases instead of fixed time limits.** v1.0.0 stopped jobs at fixed per-method ceilings and
  disabled methods after repeated timeouts; in v1.1.0 the Supervisor gives each design job a
  GPU-hour and time lease, reserved against a frozen GPU-hour budget, which bounds the job.

**Evidence and memory**

- **Campaign state is an LLM assessment.** v1.0.0 assigned one of seven states with a
  deterministic classifier that also steered fallback allocation; v1.1.0 has six states
  (`strict_duplicate_collapse` removed), chosen by the Planner and used only as advice.
- **"Recent" means the last 1.5 hours.** v1.0.0 computed recent statistics over the latest 60
  result records; v1.1.0 uses the results of the last 1.5 h of wall time (`recent_window_h`),
  with recent rates per allocated worker GPU-hour.
- **Shared task context.** Both roles receive the same context: objective and optional goals,
  target chains and hotspots (v1.0.0 withheld target identity), method descriptions with allowed
  settings, the action schema and remaining budget; they can look up archived details.
- **Explicit memory.** Per-setup tables of launches, evaluations, successes, SU and GPU-hours
  (long-term) and recent decisions with their outcomes (short-term) replace v1.0.0's card
  lifecycle, recent-tick history and method-health summaries in the LLM input.

**Evaluation**

- **Which designs are evaluated.** v1.0.0 allowed 4 AF2 evaluations per route, raised to 8, 16,
  32, 64 and beyond only after improvement; v1.1.0 reserves each launch's first N unique sequences
  (`evaluation_tranche_size`) and by default evaluates the rest as budget allows. With
  `evaluation_tail_policy: supervisor`, further designs need the Supervisor's `evaluate_more`.

**LLMs**

- **LLM choice.** Claude (Opus 5 or Sonnet 5.5 through Claude Code, no LLM GPU) or a local
  Qwen3.6-27B-FP8 with thinking on or off; v1.0.0 used local Qwen with thinking off. The exact
  LLM inputs are saved in the archive (v1.0.0 kept prompt hashes only).

## Upgrading from v1.0.0

v1.0.0 campaign files and commands do not run unchanged, v1.1.0's archive validator
rejects v1.0.0 records, and v1.0.0 behaviour is not a setting:

- `trex init`, `trex check`, `trex submit` (and `--resume`), `trex campaign init`,
  `trex campaign run` and `slurm/T-REX.slurm` are removed; use `trex prepare` and
  `sbatch RUN_DIR/launch.sbatch`. Resubmit the same `launch.sbatch` to continue a run
  that was cancelled or interrupted before its GPU-hour budget was used. `trex design`
  runs only a prepared run.
- Campaign files start with `schema: trex.campaign` (was `schema_version`). A local
  Qwen server is selected with a Qwen `llm.profile`, and its model paths move to
  `llm.server`. `run.worker_gpus`, `run.llm_gpu` (`null` for Claude) and
  `run.max_wall_hours` must be set explicitly, and an `execution` section (with
  `tranche_config_path`) is required. `policy.critic: true`,
  `policy.selector_quota_realization` and `policy.selector_adaptive_mode_window_k`
  are no longer accepted. Start from `examples/publication_campaign/campaign.yaml`.
- The `bindcraft` and `boltzgen` method families, their `backends.bindcraft_*` and
  `backends.boltzgen_*` keys and the `TREX_BINDCRAFT_REPO`, `TREX_BINDCRAFT_ENV` and
  `TREX_BOLTZGEN_*` variables are gone; use the BindCraft2 plugin or add a method as a
  plugin. `backends.qwen_model_path` and `backends.qwen_model_manifest` are refused
  (use `llm.server`). The root `.env` is replaced by `installation.env`.
- A run's records are in `RUN_DIR/archive/`, and `trex export` writes
  `<archive>_best<N>_export/` beside the archive.
