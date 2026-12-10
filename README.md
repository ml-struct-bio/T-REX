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

v1.0.0 is the version in the paper
(`git clone --branch v1.0.0 https://github.com/ml-struct-bio/T-REX.git`). v1.1.0 keeps
the objective and cutoffs; it changes the default method pool, lets the LLMs control jobs
under GPU-hour leases, and draws the AF2 evaluation model from five:
[what's new in 1.1.0](docs/whats_new_1.1.0.md).

## Installation

**Requirements.** Linux x86_64 with NVIDIA GPUs (validated on H100 80 GB), Slurm, an
NVIDIA driver for CUDA 12.8 (CUDA 13 for the default RFD4-Proteina install; its guide
has a CUDA 12 route), `git`, `git-lfs`, `cmake`, a C++ compiler, `rustc`, `jq`,
[uv](https://docs.astral.sh/uv/) 0.11.1 (e.g. `pipx install 'uv==0.11.1'`), and conda and a
CUDA 12 toolkit (`nvcc`) for PXDesign. For the LLM: one extra GPU for the local Qwen4
model (default; a driver for CUDA 13) or the Claude Code CLI. Run the installation on a
host with internet access, on storage that compute nodes also see. About 130 GB of disk
for the default pool and Qwen4.
Full list: [requirements](docs/installation.md#requirements).

**1. Clone and set up.** `trex setup` installs what every campaign needs (it can be
rerun after an interruption), including the ProteinMPNN plugin; the other default-pool
generators are plugins (step 3):

```bash
mkdir -p T-REX-home && cd T-REX-home   # one folder for T-REX and everything it installs and runs
git clone --branch v1.1.0 --depth 1 https://github.com/ml-struct-bio/T-REX.git
cd T-REX
ASSETS="$(cd .. && pwd)/T-REX-assets"        # the asset folder, outside the checkout; used again below
export UV_CACHE_DIR="$(cd .. && pwd)/uv-cache"  # uv cache on the checkout's filesystem (hardlinks, not copies)
uv run --locked --python 3.12.13 trex setup --asset-root "$ASSETS"
```

Then add the local Qwen4-35B-A3B model used by the example campaign. It downloads about
60 GB into `$ASSETS/checkpoints/Qwen4-35B-A3B-FP8` and can take hours. If it stops (for
example `The read operation timed out`), run it again: verified files are kept. Run it
before step 3, or skip it if you will use Claude. Already have the files
(Qwen/Qwen4-35B-A3B-FP8, revision `4d35041`)? Link or copy that folder to
`$ASSETS/checkpoints/Qwen4-35B-A3B-FP8` first; the command then checks them and downloads nothing.

```bash
uv run --locked --python 3.12.13 trex setup --asset-root "$ASSETS" --with-qwen4
```

**2. Check the installation** (no GPU, no LLM call; it ends with `Preflight passed.`):

```bash
source .venv-serving/bin/activate
set -a; source installation.env; set +a
trex-validate --target cd45 --asset-root "$ASSETS/targets" \
  --require-backends --verify-backend-revisions
```

**3. Install the default-pool plugins.** This downloads BindCraft2, RFD4-Proteina and
PXDesign with their weights next to the checkout, builds the CD45 alignment and writes
`../methods_runtime.json`. Then check them on a host that can read your CUDA 12 toolkit
(often a GPU node); the check prints one `OK` line per plugin:

```bash
bash scripts/install_default_pool.sh --cuda-home /usr/local/cuda-12.6   # your CUDA 12 toolkit
bash scripts/install_default_pool.sh --check
```

Each step by hand: [BindCraft2](plugins/trex-bindcraft2/README.md),
[RFD4-Proteina](plugins/trex-rfd4-proteina/README.md),
[PXDesign](plugins/trex-pxdesign/README.md).

**4. LLM access.** The example campaign uses the local Qwen4-35B-A3B model installed in
step 1 (one extra GPU). For Claude through Claude Code, see
[Claude instead of Qwen4](#claude-instead-of-qwen4) ([LLM access](docs/llm_access.md)).

## Quick Start

A first run on CD45, one of the seven benchmark targets in the asset bundle, with the
default method pool (BindCraft2, RFD4-Proteina, PXDesign, the four Proteina-Complexa search
modes, ProteinMPNN and SolubleMPNN redesign and canonical AF2 evaluation): one worker GPU,
two hours and the local Qwen4 model on a second GPU. It checks the
installation. Run every command in one shell from the T-REX checkout, starting with:

```bash
source .venv-serving/bin/activate                # the controller environment
ASSETS="$(cd .. && pwd)/T-REX-assets"            # as in Installation
RUNTIME="$(cd .. && pwd)/methods_runtime.json"   # written in Installation step 3
```

**1. Copy the example campaign** into a new campaign folder outside the checkout
(`trex prepare` refuses a checkout with uncommitted files) and add the CD45 structure
and your installation profile. Runs are written to `runs/` inside this folder:

```bash
STUDY_DIR="$(cd .. && pwd)/trex-studies/cd45"   # new campaign folder (your editable copy)
mkdir -p "$(dirname "$STUDY_DIR")"
cp -a examples/publication_campaign "$STUDY_DIR"
cp "$ASSETS/targets/bindcraft_targets/CD45.pdb" "$STUDY_DIR/"
cp installation.env "$STUDY_DIR/"            # backend paths written by trex setup
```

**2. Fill in the paths** in `installation.env`: a short temporary directory and the
BindCraft2 paths:

```bash
BC2="$(cd .. && pwd)/BindCraft2-d502f19a"     # next to T-REX and T-REX-assets
cat >> "$STUDY_DIR/installation.env" <<EOF
TMPDIR=/tmp
TREX_BINDCRAFT2_REPO=$BC2
TREX_BINDCRAFT2_PYTHON=$BC2/.venv/bin/python
TREX_BINDCRAFT2_AF2_PARAMS=$ASSETS/checkpoints/af2
EOF
```

`TMPDIR` must be at most 73 characters (socket path limit).

**3. Prepare the run.** The runtime registry combines the built-in contracts, the
plugin contracts and your runtime file. `trex campaign profile` checks the target
inputs; `trex prepare` freezes the code and inputs into a new run directory and writes
its Slurm script. Set the first three lines to your Slurm account (see `sacctmgr show assoc user=$USER format=account`), GPU partition and GPU type, and the
next two to the GPU count and hours (GPU 0 serves Qwen4, the others are workers;
GPU-h = workers × hours):

```bash
ACCOUNT=YOUR_SLURM_ACCOUNT
PARTITION=YOUR_GPU_PARTITION
GPU_TYPE=h100
GPUS=2               # Qwen4 on GPU 0 + 1 worker; GPUS=4: 3 workers
HOURS=2
CONFIG="$STUDY_DIR/campaign.qwen4.yaml"   # Claude: campaign.yaml (first see "Claude instead of Qwen4" below)
jq -s --arg path "$RUNTIME" --arg sha "$(sha256sum "$RUNTIME" | cut -d' ' -f1)" \
  '.[0] * .[1] | del(.notes) | .methods_runtime = {path: $path, sha256: $sha}' \
  "$STUDY_DIR/runtime_registry.json" "$STUDY_DIR/plugin_contracts.json" \
  > "$STUDY_DIR/runtime_registry.full.json"
trex campaign profile --config "$CONFIG"
trex prepare --config "$CONFIG" \
  --runtime-registry "$STUDY_DIR/runtime_registry.full.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --require-method bindcraft2 --require-method rfd4_proteina --require-method pxdesign \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account "$ACCOUNT" --partition "$PARTITION" --gpu-type "$GPU_TYPE" \
  --gpus "$GPUS" --max-wall-h "$HOURS"
RUN_DIR="$(ls -td "$STUDY_DIR"/runs/*/ | head -1)"   # runs/cd45-first-run-<date>-<time>
```

It prints `"status": "prepared"` when the run directory is complete. Each prepare makes a
new run directory named after the campaign and the time; after a failure, fix the cause
and run it again.

**4. Launch.**

```bash
sbatch "$RUN_DIR/launch.sbatch"
```

Every step in detail:
[first run](docs/first_run.md). Stopping a run:
[monitor and stop](docs/running.md#monitor-and-stop). To change the run length, GPUs,
LLM or methods: [customize a campaign](docs/customize.md). Your own target:
[new target](docs/new_target.md). A new design method:
[adding a design method](docs/adding_methods.md).

### Claude instead of Qwen4

Set `CONFIG="$STUDY_DIR/campaign.yaml"` in step 3 (no serving GPU; `GPUS=4`: 4 workers),
log in with `claude auth login` and add the Claude Code path to `installation.env`:

```bash
echo "TREX_CLAUDE_BINARY=$(command -v claude)" >> "$STUDY_DIR/installation.env"
# if compute nodes reach the internet only through an environment module:
# echo "TREX_CLAUDE_PROXY_MODULE=<module>" >> "$STUDY_DIR/installation.env"
```

[Claude Code CLI](docs/claude-cli.md) covers site proxies.

## Checking Results

```bash
trex status "$RUN_DIR"                 # progress, any time
trex report "$RUN_DIR"                 # HTML + JSON report in $RUN_DIR/reports/<capture>/
trex readout --run "$RUN_DIR"          # after the job ends: writes $RUN_DIR/final_su.json
```

The result of a run is `su` and `run_su_per_allocated_worker_gpu_h_total` in
`final_su.json`, when its `status` is `final_at_cutoff`. Other statuses, exporting
structures and the archive files: [outputs and analysis](docs/outputs-and-analysis.md).
Without GPUs, the [CPU demo](examples/analysis_demo/README.md) shows these tools on a
synthetic run.

## Documentation

All commands: [all commands](docs/running.md#all-commands); run `<command> --help` for
options.

| Document | What it covers |
|---|---|
| [How T-REX works](docs/how_it_works.md) | The Planner, Supervisor, controller and worker loop |
| [Installation](docs/installation.md) | Requirements, what `trex setup` does, caches, manual installation, checks |
| [Assets](docs/assets.md) | Weights and target structures, their upstream sources, site mirrors, verification |
| [LLM access](docs/llm_access.md) | Claude Code and local Qwen profiles |
| [Claude Code CLI](docs/claude-cli.md) | Login on compute nodes, proxies, token file |
| [First run (CD45)](docs/first_run.md) | Step-by-step first run with the default pool, and scaling up |
| [Customize a campaign](docs/customize.md) | What to edit to change run length, GPUs, LLM, methods, target or cutoffs |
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
