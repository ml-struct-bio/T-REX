# T-REX: Agentic campaign control for high-throughput de novo binder design

Minkyu Jeon, Jinyeop Song, Jina Kim, Ellen D. Zhong

Princeton University · Massachusetts Institute of Technology

[Paper](https://doi.org/10.64898/2026.09.22.753604) · [Documentation](#documentation) ·
[What's New in 1.1.0](#whats-new-in-110) · [Quick Start](#quick-start) · [Citation](#citation)

<p align="center">
  <img src="docs/images/figure1.png" width="900" alt="Overview of T-REX">
</p>

<p align="center"><em>Figure 1 of the paper. It shows the paper's (v1.0.0) method set;
version 1.1.0 changes the method pool (see
<a href="#whats-new-in-110">What's New in 1.1.0</a>).</em></p>

_Abstract._ Progress in artificial intelligence has produced a rapidly growing
ecosystem of methods for *de novo* protein design. With access to many specialized
and often complementary tools, how does one use them effectively, especially with a
finite compute budget? Here, we introduce Target-adaptive Rescue–Explore–eXploit
(T-REX), an agentic protein binder design framework that orchestrates multiple
state-of-the-art protein generative models and structure evaluators. Over the course
of a design campaign, T-REX leverages large language model (LLM) agents to reason
over accumulating outcomes and decide whether to rescue promising candidates,
explore alternative settings, or exploit productive routes, while a deterministic
controller validates and schedules proposed actions. Across seven targets, we find
that T-REX adaptively allocates its compute across methods in a target-dependent
manner and achieves the highest throughput of structurally distinct hits compared to
all baselines. These results suggest that adaptive orchestration can complement
increasingly powerful protein design models, and we openly release T-REX to support
compute-efficient binder design workflows.

## What's New in 1.1.0

v1.0.0 is the version described in the paper
(`git clone --branch v1.0.0 https://github.com/ml-struct-bio/T-REX.git`). v1.1.0 keeps
the objective (structurally unique strict successes, SU, per worker GPU-hour) and the
default strict-success cutoffs. The main changes:

- **Method pool.** The default pool has the four Proteina-Complexa search modes,
  BindCraft2, RFD4-Proteina, PXDesign and ESMFold2-design as generators, plus ProteinMPNN
  redesign and canonical AF2 evaluation. RFdiffusion3, GuideFlip and Protenix are optional
  plugins outside the default pool: install the plugin and add its family to
  `run.enabled_families` ([plugins](docs/plugins.md)). BindCraft (v1) and BoltzGen are not
  included.
- **The LLMs control the jobs.** New design setups start only on the Supervisor's approval,
  under a GPU-hour lease it can extend or stop; the controller may also re-run a setup
  that just produced a new SU. A failed decision approves nothing new.
- **Idle GPUs stay busy.** While the LLMs think, a free GPU runs queued evaluations and
  approved jobs; if nothing is queued, it runs a copy of a setup that just produced a new SU.
- **Prepared runs and a final readout.** `trex prepare` freezes the inputs and a copy of
  the source into a run directory; `trex readout` writes the final SU to `final_su.json`.

All changes: [what's new in 1.1.0](docs/whats_new_1.1.0.md).

## Installation

**Requirements.** Linux x86_64 with NVIDIA GPUs and Slurm (recorded validation used
NVIDIA H100 80 GB); storage visible from login and compute nodes; `git`, `git-lfs`,
`cmake`, a C++ compiler, `rustc` and `uv` 0.11.1 for `trex setup`; an
NVIDIA driver compatible with CUDA 12.8; and an LLM: a Claude subscription for Claude
Code, or one additional GPU for a local Qwen model. Run the installer on a host with
outbound network access. Full list: [requirements](docs/installation.md#requirements).

**1. Clone T-REX and install uv 0.11.1** (a small virtual environment that holds only
uv; `pipx install 'uv==0.11.1'` works as well; skip the last three lines if uv 0.11.1
is already on your `PATH`):

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/ml-struct-bio/T-REX.git
cd T-REX
python3 -m venv ../uv-0.11.1
../uv-0.11.1/bin/python -m pip install 'uv==0.11.1'
export PATH="$(cd .. && pwd)/uv-0.11.1/bin:$PATH"
```

**2. Run `trex setup`.** Put the asset folder outside the checkout (`trex prepare`
refuses a checkout with uncommitted files). Add `--with-qwen` only if you will use the
local Qwen LLM.

```bash
uv run --locked --python 3.12.13 trex setup \
  --asset-root "$(cd .. && pwd)/T-REX-assets"
```

It downloads and verifies the pinned backends, weights and benchmark targets, builds the
environments and Foldseek/MMseqs2, and writes `installation.env`. `--with-qwen` adds the
Qwen model. An interrupted setup can be rerun; details:
[installation](docs/installation.md), [assets](docs/assets.md).

**3. Activate the controller environment and check the installation** (no GPU, no
LLM call; it ends with `Preflight passed.`):

```bash
source .venv-serving/bin/activate
set -a; source installation.env; set +a
trex-validate --target cd45 --asset-root "$(cd .. && pwd)/T-REX-assets/targets" \
  --enabled-families complexa_beam,proteinmpnn_redesign,structure_refilter \
  --require-backends --verify-backend-revisions
```

**Method plugins.** The quick start needs no plugin. Other generators are separate
packages under `plugins/`; install the ones you use into the controller environment
([plugins](docs/plugins.md)).

### LLM access

| `llm.profile` | Model | Needs |
|---|---|---|
| `opus5_32k_medium` | Claude Opus 5 through Claude Code | Claude subscription login; no GPU |
| `sonnet55_32k_medium` | Claude Sonnet 5.5 through Claude Code | Claude subscription login; no GPU |
| `qwen_32k` | Local Qwen3.6-27B-FP8, thinking on | vLLM serving environment, weights, one GPU |
| `qwen_32k_nothink` | Local Qwen3.6-27B-FP8, thinking off (Planner temperature 0.2, Supervisor 0.0); the recommended Qwen profile | as above |

For Claude, run `claude auth login` and set `run.llm_gpu: null`; for Qwen, merge
[qwen.fields.yaml](examples/publication_campaign/qwen.fields.yaml) into your campaign.
Details: [LLM access](docs/llm_access.md).

## Configuration

What to change, and where. A prepared run is frozen: to change anything, edit the
files and prepare a new run.

| To change | Edit | Notes |
|---|---|---|
| Run length | `run.max_wall_hours` in `campaign.yaml` | Also the Slurm `--time`; the worker GPU-hour budget is workers × hours |
| Number of GPUs | `run.worker_gpus` in `campaign.yaml`, e.g. `['0', '1', '2', '3']` | Indices `0..N-1`; give at least one CPU per worker with `--cpus-per-task` |
| LLM | `llm.profile` in `campaign.yaml` | Claude profiles in [LLM access](#llm-access); for local Qwen merge [qwen.fields.yaml](examples/publication_campaign/qwen.fields.yaml) and run `trex setup --with-qwen` |
| Design methods | `run.enabled_families` in `campaign.yaml` | Keep `structure_refilter` (canonical AF2). Other Complexa modes are already in `runtime_registry.json`; plugins: [plugins](docs/plugins.md) |
| Target | `target:` in `campaign.yaml`, plus the structure, constraint, residue map and `memory.target_context_path` files | [New target](docs/new_target.md) |
| Strict-success cutoffs | `execution.strict_thresholds` in `campaign.yaml` | Defaults: pLDDT ≥ 90, iPAE ≤ 7/31, binder scRMSD < 1.5 Å ([definitions](docs/definitions.md)) |
| Secondary goals | `variant` section and goals file | [Goals](docs/goals.md) |
| Where runs go | `run.archive_root` in `campaign.yaml` | Pass the same path as `trex prepare --runs-root` |
| Seed | `run.seed` in `campaign.yaml` | |
| Backend paths, Claude Code path, `TMPDIR` | `installation.env` | Written by `trex setup`; template [installation.env.example](examples/publication_campaign/installation.env.example) |
| Slurm account, partition, GPU type, CPUs, memory, LLM call cap | `trex prepare` options | [All options](docs/running.md) |

Keep the other `execution` and `policy` values of the example. Every field:
[configuration](docs/configuration.md).

## Quick Start

A first run on CD45, one of the seven benchmark targets in the asset bundle: one
worker GPU, two hours, Claude Code, and only built-in methods (Proteina-Complexa beam
search, ProteinMPNN redesign and canonical AF2 evaluation). It checks the
installation end to end; it is not a benchmark. Run every command from the T-REX
checkout with the controller environment active (`source .venv-serving/bin/activate`).

**1. Copy the example campaign** outside the checkout (`trex prepare` refuses a
checkout with uncommitted files) and add the CD45 structure and your installation
profile:

```bash
STUDY_DIR=$HOME/trex-studies/cd45            # your campaign folder
ASSETS=/absolute/path/to/T-REX-assets         # the --asset-root of trex setup
RUNS_ROOT=$HOME/trex-runs                     # where run directories are created
mkdir -p "$(dirname "$STUDY_DIR")" "$RUNS_ROOT"
cp -a examples/publication_campaign "$STUDY_DIR"
cp "$ASSETS/targets/bindcraft_targets/CD45.pdb" "$STUDY_DIR/"
cp installation.env "$STUDY_DIR/"            # backend paths written by trex setup
```

**2. Fill in three values.** The run directory location in `campaign.yaml`, and
the Claude Code path and a short temporary directory in `installation.env`:

```bash
sed -i "s|/REPLACE/absolute/path/to/trex-runs|$RUNS_ROOT|" "$STUDY_DIR/campaign.yaml"
echo "TREX_CLAUDE_BINARY=$(command -v claude)" >> "$STUDY_DIR/installation.env"
echo "TMPDIR=/tmp" >> "$STUDY_DIR/installation.env"   # at most 73 characters (socket path limit)
```

If compute nodes reach the Claude service only through a site proxy module, also add
`TREX_CLAUDE_PROXY_MODULE=<module>` ([Claude Code CLI](docs/claude-cli.md)).

**3. Prepare the run.** `trex campaign profile` checks the target inputs;
`trex prepare` freezes the code and inputs into a new run directory and writes its
Slurm script. Replace the Slurm account and partition with yours:

```bash
RUN_DIR=$RUNS_ROOT/cd45-first-run
trex campaign profile --config "$STUDY_DIR/campaign.yaml"
trex prepare --config "$STUDY_DIR/campaign.yaml" \
  --runtime-registry "$STUDY_DIR/runtime_registry.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --runs-root "$RUNS_ROOT" --run-id cd45-first-run \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account YOUR_SLURM_ACCOUNT --partition YOUR_GPU_PARTITION --gpu-type h100
```

It prints `"status": "prepared"` when the run directory is complete. Prepare never
reuses a run directory: after a failure, fix the cause and use a new `--run-id`.

**4. Launch, watch and read the result.**

```bash
sbatch "$RUN_DIR/launch.sbatch"
trex status "$RUN_DIR"                 # progress, any time
trex readout --run "$RUN_DIR"          # after the job ends: writes $RUN_DIR/final_su.json
```

To stop generating new designs while admitted evaluations finish:
`python scripts/tranche_operator.py --archive-root "$RUN_DIR/archive" stop-generation
--note "reason"`. To stop at once, `scancel` the job; resubmitting the same
`launch.sbatch` resumes a run whose GPU-hour budget is not used up. Every step in
detail: [first run](docs/first_run.md).

### CPU demo

The demo needs no GPU, model weights, LLM account or backend installation. From a
fresh clone, with Python 3.10–3.12:

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/ml-struct-bio/T-REX.git
cd T-REX
python3 -m venv .venv-reader
source .venv-reader/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python examples/analysis_demo/run_demo.py --out ./demo-output
trex-analyze validate --archive-root ./demo-output/archive
trex-analyze summary --archive-root ./demo-output/archive
trex status ./demo-output/archive
trex report ./demo-output/archive ./demo-output/report
```

Open `demo-output/report/index.html` in a browser. The archive is synthetic: no design,
prediction or SU calculation takes place. See [the demo](examples/analysis_demo/README.md).

## Checking Results

During and after a run (CPU only; these commands read the archive):

```bash
trex status "$RUN_DIR"                             # progress and archive integrity
trex report "$RUN_DIR"                             # HTML + JSON report in $RUN_DIR/reports/<capture>/
trex-analyze summary --archive-root "$RUN_DIR/archive" --json
tail -n 60 "$RUN_DIR"/logs/controller-*.log
```

What the messages mean and how to stop a run: [monitor and stop](docs/running.md#monitor-and-stop).

### Final SU: `final_su.json`

After the job ends, `trex readout --run "$RUN_DIR"` writes `$RUN_DIR/final_su.json`.
Use `su` and `run_su_per_allocated_worker_gpu_h_total` from a `final_at_cutoff`
readout as the result of a run.

- `final_at_cutoff`: the allocation closed with no evaluation or decision still running; the count is final.
- `provisional_cutoff`: the cutoff record is missing, not closed, or the archive changed after it; the count may change.
- `clustering_incomplete`: no count; the Foldseek pass failed or did not cover every strict success.
- `unknown`: no count (see `unknown_reasons`).

All fields: [final SU readout](docs/outputs-and-analysis.md#final-su-readout). Strict
success and SU: [definitions](docs/definitions.md).

**Structures.** `trex export "$RUN_DIR" --n 100 --foldseek-binary /path/to/foldseek
--mmseqs-binary /path/to/mmseqs` writes the top-ranked strict successes with a
manifest beside the archive, and `trex-panel` selects a structurally diverse panel
([outputs and analysis](docs/outputs-and-analysis.md)).

## CLI Reference

| Command | Description |
|---|---|
| `trex setup` | Install pinned backends, environments, tools, checkpoints and profiles |
| `trex campaign profile` | Check a campaign's inputs and print the target identity |
| `trex prepare` | Write and verify a source-frozen run directory with its `launch.sbatch` |
| `trex status` | Summarize progress and archive integrity |
| `trex report` | Write a read-only HTML and JSON report of a run |
| `trex readout` | Final SU on CPU after the allocation ends (`final_su.json`) |
| `trex export` | Write a ranked manifest and copy selected structures |
| `trex-analyze` | Validate, summarize, trace and describe an archive (`validate`, `summary`, `trace`, `schema`) |
| `trex-validate` | Installation and target checks without GPU or LLM |
| `trex-panel` | Select a structurally diverse panel |
| `trex-backend` | Inspect and scaffold method plugins |

Every command, including certification, campaign inspection and target tools:
[all commands](docs/running.md#all-commands). Run `<command> --help` for its options.

## Documentation

| Document | What it covers |
|---|---|
| [How T-REX works](docs/how_it_works.md) | The Planner, Supervisor, controller and worker loop |
| [Installation](docs/installation.md) | Requirements, what `trex setup` does, caches, manual installation, checks |
| [Assets](docs/assets.md) | Weights and target structures, their upstream sources, site mirrors, verification |
| [LLM access](docs/llm_access.md) | Claude Code and local Qwen profiles |
| [Claude Code CLI](docs/claude-cli.md) | Login on compute nodes, proxies, token file |
| [First run (CD45)](docs/first_run.md) | Step-by-step minimal run and scaling up |
| [Configuration](docs/configuration.md) | `campaign.yaml` fields |
| [Preparing and running](docs/running.md) | `trex prepare`, runtime registry, run directory, controller settings, monitor and stop, operator commands, all commands |
| [Outputs and analysis](docs/outputs-and-analysis.md) | Archive files, monitoring, export, panels, interpreting results |
| [Definitions](docs/definitions.md) | Strict success, canonical AF2 evaluation, SU, GPU-hour denominator |
| [New target](docs/new_target.md) | Structure, constraint, residue map and target context |
| [Goals and objectives](docs/goals.md) | Secondary goals, optimizers, diagnostics |
| [Method plugins](docs/plugins.md) | Optional method packages and their READMEs |
| [Adding a design method](docs/adding_methods.md) | Building and qualifying a method plugin |
| [Extending T-REX](docs/extending.md) | Own target, new method and secondary goals in brief |
| [File formats](docs/file_formats.md) | Document schemas and presentation names |
| [Reproducibility](docs/reproducibility.md) | Run identity, software pins and validation scope |
| [Citations](docs/citations.md) | Official sources and research references of the tools |
| [Third-party tools and licences](docs/third_party.md) | Licences and modified upstream files |
| [What's new in 1.1.0](docs/whats_new_1.1.0.md) | Full change list |
| [CD45 campaign example](examples/publication_campaign/README.md) | Example files, Qwen fields, full method pool, optional observations |
| [Analysis demo](examples/analysis_demo/README.md) | Synthetic CPU-only archive |

## Citation

```bibtex
@article{jeon2026agentic,
  title={Agentic campaign control for high-throughput de novo binder design},
  author={Jeon, Minkyu and Song, Jinyeop and Kim, Jina and Zhong, Ellen D},
  journal={bioRxiv},
  year={2026},
  doi={10.64898/2026.09.22.753604},
  publisher={Cold Spring Harbor Laboratory}
}
```

Please also credit the tools you use ([software references](docs/citations.md)).

## License

T-REX code uses the [MIT licence](LICENSE); each tool and model keeps its own licence
([third-party tools and licences](docs/third_party.md)). The two PXDesignBench
regression fixtures retain their
[upstream Apache-2.0 licence](trex/tests/fixtures/pxdesignbench_gpu/LICENSE).
Contributing and tests: [CONTRIBUTING.md](CONTRIBUTING.md). Security:
[SECURITY.md](SECURITY.md).
