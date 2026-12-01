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
  secondary goals guide the LLMs but never change strict success or SU.
- **Scheduling.** While the LLMs deliberate, free workers can start queued AF2
  evaluations and design launches that were already approved; when that queue is
  empty, the controller can repeat the setup behind the most recent new SU once. The
  Foldseek clustering that runs before each decision and the structural-root
  clustering run in parallel, each with up to 8 threads (half of the CPUs). If
  planning fails repeatedly, approved work keeps running, planning is retried with a
  growing delay (up to 15 minutes) and the run records
  `planning_fault.json`. The effect of these changes on GPU idle time is still being
  measured.
- **Installation.** `trex setup` installs one design environment (Complexa, AF2,
  ProteinMPNN) and the LLM serving environment, and writes `installation.env` for
  `trex prepare`.

## Upgrading from v1.0.0

v1.0.0 campaign files and commands do not run unchanged:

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
