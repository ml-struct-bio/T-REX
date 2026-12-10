# Customize a campaign

Start from the campaign folder you copied in the [Quick Start](../README.md#quick-start)
(`$STUDY_DIR`). Edit its files, then prepare a new run: a prepared run is frozen.
`campaign.yaml` below means the campaign file you prepare (`$CONFIG`:
`campaign.qwen4.yaml` for Qwen4, `campaign.yaml` for Claude).

| To change | Edit |
|---|---|
| Run length | `HOURS` in the Quick Start (`trex prepare --max-wall-h`, which overrides `run.max_wall_hours`); also the Slurm `--time`; GPU-hour budget = workers × hours |
| Number of GPUs | `GPUS` in the Quick Start (`trex prepare --gpus`, which overrides `run.worker_gpus`; with Qwen, GPU 0 serves the model); at least one CPU per worker (`--cpus-per-task`) |
| LLM | `llm.profile` in `campaign.yaml`; Qwen4: [campaign.qwen4.yaml](../examples/publication_campaign/campaign.qwen4.yaml), Qwen3.6: [qwen.fields.yaml](../examples/publication_campaign/qwen.fields.yaml) ([LLM access](llm_access.md)) |
| Design methods | `run.enabled_families` in `campaign.yaml`; keep `structure_refilter` (canonical AF2) ([plugins](plugins.md)) |
| Target | `target:` in `campaign.yaml` plus the structure, constraint, residue map and target context files ([new target](new_target.md)) |
| Strict-success cutoffs | `execution.strict_thresholds` in `campaign.yaml` (defaults pLDDT ≥ 90, iPAE ≤ 7/31, binder scRMSD < 1.5 Å) |
| Secondary goals | `variant` section and goals file ([goals](goals.md)) |
| Where runs go | `run.archive_root` in `campaign.yaml` (example: `runs`, relative to the campaign folder) |
| Seed | `run.seed` in `campaign.yaml` |
| Backend paths, Claude Code path, `TMPDIR` | `installation.env` (template [installation.env.example](../examples/publication_campaign/installation.env.example)) |
| Slurm account, partition, GPU type, CPUs, memory, LLM call cap | `trex prepare` options ([all options](running.md)) |

Keep the other `execution` and `policy` values of the example. Every field:
[configuration](configuration.md).

**Add a new design method.** [Adding a design method](adding_methods.md) builds a
plugin package; [extending T-REX](extending.md) gives the short version.
