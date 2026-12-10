# What's new in 1.1.0

<!-- TODO(author): confirm the release date. -->
_Released 2026-12-10._

## Highlights

- The default methods are now BindCraft2, RFD4-Proteina, PXDesign, Proteina-Complexa
  (four search modes), and ProteinMPNN and SolubleMPNN redesign. BindCraft2,
  RFD4-Proteina and PXDesign are installed as plugins. To add your own method, run
  `trex-backend init --package`.
- The Supervisor LLM now decides which design jobs to start, extend or stop, instead of
  only advising. When it starts a job, it sets how many GPU-hours and how much time the
  job may use, and that amount is set aside from the campaign's budget.
- LLM calls no longer pause the campaign. While the Planner or Supervisor is thinking,
  idle GPUs keep running queued designs and AF2 evaluations.
- You can use Claude (Opus 5 or Sonnet 5.5, through Claude Code) or a local Qwen model,
  chosen with `llm.profile`. Claude needs no GPU, so every GPU goes to design.
- New commands: `trex setup` installs everything, `trex prepare` creates a run directory
  with all inputs frozen, and `trex status`, `trex report` and `trex readout` show
  progress and final results.

## Upgrading from v1.0.0

- **Methods.** BindCraft (v1) and BoltzGen are no longer included. These methods can be
  added back as a plugin ([adding methods](adding_methods.md)).
  <!-- TODO(author): say whether BoltzGen is planned as a plugin or dropped for good. -->
- **No warm start.** Campaigns no longer open with fixed seed jobs. Every design setup
  now comes from a Planner hypothesis card.
- **New workflow.** Runs are created with `trex prepare` and launched with
  `sbatch RUN_DIR/launch.sbatch`. To change anything, prepare a new run.
- **Configuration.** <!-- TODO(author): say whether a v1.0.0 campaign.yaml still works
  in v1.1.0 or must be rewritten; link a migration example if one exists. --> Start from
  `examples/publication_campaign/` ([configuration](configuration.md)).
- **Requirements.** The default RFD4-Proteina install needs an NVIDIA driver for CUDA 13
  (its README describes a CUDA 12 route). PXDesign needs conda and a CUDA 12 toolkit
  (`nvcc`). Full list: [requirements](installation.md#requirements).

## At a glance: v1.0.0 vs v1.1.0

| | v1.0.0 (paper) | v1.1.0 |
|---|---|---|
| Default methods | BindCraft, BoltzGen, 4 Complexa modes, ProteinMPNN | BindCraft2, RFD4-Proteina, PXDesign, 4 Complexa modes, ProteinMPNN, SolubleMPNN |
| AF2 model | AlphaFold-Multimer v3 `model_1` | One of the five models, chosen per evaluation |
| scRMSD superposition | On the target | On the binder (as in Complexa's benchmark) |
| AF2 evaluation budget | 4 per route, raised to 8, 16, 32, … after improvement | First N unique sequences per launch, then the rest as budget allows |
| LLM | Local Qwen, thinking off | Local Qwen4 or Qwen3.6, or Claude |
| LLM calls | Synchronous, inside the controller loop | One decision at a time, in the background |
| Who starts jobs | The Supervisor advises; code picks the starts | The Supervisor's `continue` |
| Job limits | Fixed time ceilings per method; methods disabled after repeated timeouts | A GPU-hour and time lease per job |
| Opening jobs | Fixed seed jobs plus rule-based candidates | Planner hypothesis cards only |
| R/E/X selection | A mixture with per-mode quotas | One ranked list; each candidate tagged R, E or X |
| Campaign state | 7 states from a deterministic classifier, used for allocation | 6 states chosen by the Planner, advisory only |
| "Recent" statistics | The last 60 results | The last 1.5 h of wall time |
| Target identity in the LLM prompt | Withheld | Provided (chains and hotspots) |

