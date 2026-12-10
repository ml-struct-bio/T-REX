# What's new in 1.1.0

v1.0.0 is the version used for the T-REX paper and stays available as the Git tag
`v1.0.0` (`git clone --branch v1.0.0 https://github.com/ml-struct-bio/T-REX.git`).
v1.1.0 keeps the objective (SU per worker GPU-hour) and the default strict-success
cutoff values. The changes, by topic:

**Methods and evaluation**

- **Methods and plugins.** The default pool changes from BindCraft, BoltzGen, the four
  Proteina-Complexa search modes and ProteinMPNN redesign (v1.0.0) to BindCraft2,
  RFD4-Proteina and PXDesign (plugins under `plugins/`), the four Proteina-Complexa search modes,
  ProteinMPNN and SolubleMPNN redesign (`plugins/trex-proteinmpnn`, installed by `trex setup`) and canonical AF2 evaluation; ESMFold2-design, RFdiffusion3, GuideFlip and Protenix are optional plugins;
  `trex-backend init --package` starts a new one
  ([adding methods](adding_methods.md)).
- **Evaluation.** Strict success comes from one AF2 evaluation per design: the
  canonical AF2 protocol for designs admitted for evaluation, or Complexa's own AF2
  check for Complexa designs under the default observation profile
  (`canonical_af2_structural`)
  ([canonical AF2 evaluation](definitions.md#canonical-af2-evaluation)). The cutoffs are
  unchanged. v1.0.0 used AlphaFold-Multimer v3 model_1 and measured scRMSD after
  superposing the target; v1.1.0 draws one of the five models per evaluation
  ([AF2 model choice](reproducibility.md#af2-model-choice)), superposes the binder on
  itself as in Complexa's benchmark, and evaluates and credits identical sequences once.
- **Which designs are evaluated.** v1.0.0 allowed 4 AF2 evaluations per route, raised to 8, 16,
  32, 64 and beyond only after improvement; v1.1.0 always evaluates each launch's first N unique
  sequences (N = `evaluation_tranche_size`, budget reserved at launch) and by default evaluates
  the rest as budget allows. With
  `evaluation_tail_policy: supervisor`, further designs need the Supervisor's `evaluate_more`.
- **Scheduling.** While the LLMs deliberate, free workers start queued AF2 evaluations and
  approved design launches; when nothing is queued, the controller fills free workers with
  copies of setups that recently produced a new SU. The LLMs see the worker capacity expected
  until the next decision. The Foldseek clustering that runs before each decision and the
  structural-root clustering run in parallel, each with half the job's CPUs, at most 8 threads.

**LLMs and decisions**

- **LLM choice.** One `llm.profile` selects the LLM: the local Qwen4-35B-A3B-FP8 model
  (`qwen4_32k_nothink`, thinking off; the README example `campaign.qwen4.yaml`), a local
  Qwen3.6-27B-FP8 model (`qwen_32k_nothink` thinking off, or `qwen_32k` thinking on), or
  Claude (Opus 5 or Sonnet 5.5 through the Claude Code CLI; no LLM GPU, every GPU is a
  design worker). v1.0.0 used local Qwen with thinking off.
- **Asynchronous planning.** v1.0.0 called the Planner and Supervisor synchronously in the
  controller loop; v1.1.0 runs one LLM decision at a time in the background while results
  are collected and approved work is dispatched.
- **The Supervisor starts and controls jobs.** In v1.0.0 the Supervisor advised and code chose
  the starts; in v1.1.0 new design setups start on the Supervisor's `continue` (the controller may
  also re-run a setup that just produced a new SU), `extend` and `stop` control running jobs, and
  `evaluate_more` requests more evaluation. Each action is checked against the GPU-hour budget
  before it is committed.
- **Leases instead of fixed time limits.** v1.0.0 stopped jobs at fixed per-method ceilings and
  disabled methods after repeated timeouts; in v1.1.0 the Supervisor gives each design job a
  GPU-hour and time lease, reserved against a frozen GPU-hour budget, which bounds the job.
- **A failed decision authorizes nothing.** v1.0.0 fell back to rule-based allocation after an
  invalid LLM output; in v1.1.0 a failed or abstaining decision starts no new work, while
  approved jobs and evaluations finish. If planning fails repeatedly, planning is retried with
  a growing delay (up to 15 minutes) and the run records `planning_fault.json`.
- **No Critic.** v1.0.0 also ran an advisory LLM Critic by default (`policy.critic`);
  v1.1.0 campaigns have no Critic.
- **Saved LLM inputs.** The exact LLM inputs are saved in the archive (v1.0.0 kept prompt
  hashes only).

**Planner and Supervisor**

- **No warm start.** v1.0.0 opened every campaign with fixed seed jobs (Complexa beam, BoltzGen,
  BindCraft) and later added rule-based candidates; in v1.1.0 new design setups come only from
  the Planner's hypothesis cards.
- **Simpler hypothesis cards.** v1.0.0 cards carried R/E/X weights, predicted metric changes and
  an automatic supported/contradicted/retired lifecycle; v1.1.0 cards hold an intent, a free-text
  description, cited evidence and concrete method, settings and parent proposals.
- **R/E/X decisions without quotas.** Every start is still a rescue, explore or exploit (R/E/X)
  decision. v1.0.0's Supervisor returned an R/E/X mixture with per-mode and global ranks, which a
  deterministic selector turned into starts; v1.1.0's Supervisor assigns each candidate its R/E/X
  mode and ranks all candidates in one list, and starts follow that ranking with no mixture or
  per-mode quota.

**Evidence and memory**

- **Campaign state is an LLM assessment.** v1.0.0 assigned one of seven states with a
  deterministic classifier that also steered fallback allocation; v1.1.0 has six states
  (without `strict_duplicate_collapse`), chosen by the Planner and used only as advice.
- **"Recent" means the last 1.5 hours.** v1.0.0 computed recent statistics over the latest 60
  result records; v1.1.0 uses the results of the last 1.5 h of wall time, with recent rates per
  allocated worker GPU-hour.
- **Shared task context.** Both roles receive the same context: objective and optional goals,
  target chains and hotspots (v1.0.0 withheld target identity), method descriptions with allowed
  settings, the action schema and remaining budget.
- **Explicit memory.** Per-setup tables of launches, evaluations, successes, SU and GPU-hours
  (long-term) and recent decisions with their outcomes (short-term) take the place of v1.0.0's
  card lifecycle, recent-tick history and method-health summaries in the LLM input. Each
  decision also sees a per-method comparison: GPU-hours, SU and SU per GPU-hour with a 90%
  Poisson interval, labelled measured, not ruled out, below best or unknown.

**Results, targets and goals**

- **Results.** `trex readout` reclusters all strict successes after a run and writes
  `final_su.json` (SU, SU per worker GPU-hour, a TM-score sweep and a final or
  provisional status). `trex status` shows progress while a run is going, and
  `trex report` writes an HTML/JSON snapshot of a run.
- **Targets and goals.** A campaign names its own target files (structure,
  constraints, residue map, target context with the exact sequence). Optional
  secondary goals (for example affinity or pH dependence), goal tools and
  cross-model predictions guide the LLMs but never change strict success or SU.

**Running a campaign**

- **Prepared runs.** `trex prepare` checks the target files and method contracts,
  copies the source and freezes every input into a run directory, which you launch
  with `sbatch RUN_DIR/launch.sbatch`. To change anything, prepare a new run. Each run
  gets `runs/<campaign>-<date>-<time>` in the campaign folder; `--gpus N` sets the
  allocation (a local model serves on GPU 0 and the other GPUs are workers; with Claude
  every GPU is a worker).
- **Installation.** `trex setup` downloads the assets from their upstream sources (every
  file checked by SHA256; a checkpoint folder may be a link to a copy you already have),
  installs one design environment (Complexa, AF2, ProteinMPNN) and the controller
  environment `.venv-serving` and the default-pool plugins BindCraft2, RFD4-Proteina and
  PXDesign, and writes `installation.env` for `trex prepare`; `--with-qwen4` adds the Qwen4
  weights and `.venv-serving-qwen4`. A rerun keeps what is already installed or downloaded.
