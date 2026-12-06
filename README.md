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

- **Method pool.** The default pool has BindCraft2, RFD4-Proteina and PXDesign as
  generators, plus ProteinMPNN redesign and canonical AF2 evaluation. The four
  Proteina-Complexa search modes are built in but outside the default pool;
  ESMFold2-design, RFdiffusion3, GuideFlip and Protenix are optional plugins. Add any of
  them to `run.enabled_families` ([plugins](docs/plugins.md)). BindCraft (v1) and BoltzGen
  are not included.
- **The LLMs control the jobs.** New design setups start only on the Supervisor's approval,
  under a GPU-hour lease it can extend or stop; the controller may also re-run a setup
  that just produced a new SU. A failed decision approves nothing new.
- **Planning runs in the background.** While the Planner and Supervisor decide, a free GPU
  still takes queued evaluations and approved jobs, or, if nothing is queued, a copy of a
  setup that just produced a new SU.
- **Evaluation.** A design is still judged by one AF2-Multimer evaluation against the same
  cutoffs, but the model is drawn from the five AF2-Multimer v3 models (v1.0.0 used
  model_1), scRMSD superposes the binder on itself as in Complexa's benchmark, and
  identical sequences are evaluated and credited once ([definitions](docs/definitions.md)).

All changes: [what's new in 1.1.0](docs/whats_new_1.1.0.md).

## Installation

**Requirements.** Linux x86_64 with NVIDIA GPUs (validated on H100 80 GB), Slurm, an
NVIDIA driver for CUDA 12.8 (CUDA 13 for the default RFD4-Proteina install; its guide
has a CUDA 12 route), `git`, `git-lfs`, `cmake`, a C++ compiler, `rustc`, `jq` and
[uv](https://docs.astral.sh/uv/) 0.11.1 (e.g. `pipx install 'uv==0.11.1'`). For the LLM:
the Claude Code CLI (`claude` on `PATH`) or one extra GPU for a local Qwen model. Run the
installation on a host with internet access, on storage that compute nodes also see.
Full list: [requirements](docs/installation.md#requirements).

**1. Clone and set up.** `trex setup` installs what every campaign needs (it can be
rerun after an interruption); the default-pool generators are plugins (step 3):

- one design environment with the canonical AF2 evaluation, ProteinMPNN and
  Proteina-Complexa (its four search modes are optional built-in methods)
- Complexa, AF2 and ProteinMPNN weights and the seven benchmark target structures, in
  the asset folder `$ASSETS` (keep it outside the checkout)
- Foldseek and MMseqs2
- the controller environment `.venv-serving` and `installation.env` (backend paths)
- with `--with-qwen`: the local Qwen model

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/ml-struct-bio/T-REX.git
cd T-REX
ASSETS="$(cd .. && pwd)/T-REX-assets"        # the asset folder; used again below
uv run --locked --python 3.12.13 trex setup --asset-root "$ASSETS"
```

**2. Check the installation** (no GPU, no LLM call; it ends with `Preflight passed.`):

```bash
source .venv-serving/bin/activate
set -a; source installation.env; set +a
trex-validate --target cd45 --asset-root "$ASSETS/targets" \
  --enabled-families proteinmpnn_redesign,structure_refilter \
  --require-backends --verify-backend-revisions
```

**3. Install the default-pool plugins** with the Install steps of
[BindCraft2](plugins/trex-bindcraft2/README.md) (1–3; its paths are set in Quick Start
step 2), [RFD4-Proteina](plugins/trex-rfd4-proteina/README.md) (1–5) and
[PXDesign](plugins/trex-pxdesign/README.md) (1–5; step 4 also builds the CD45
alignment). Then combine the RFD4-Proteina and PXDesign runtime entries into one file:

```bash
RUNTIME="$(cd .. && pwd)/methods_runtime.json"   # used again in the Quick Start
# RFD4_HOME and PX: the folders you chose in the RFD4-Proteina and PXDesign guides
jq -s '{methods: (map(.methods) | add)}' \
  "$RFD4_HOME/methods_runtime.rfd4_proteina.json" \
  "$PX/methods_runtime.json" > "$RUNTIME"
```

**4. LLM access.** Claude through Claude Code (`claude auth login`; no LLM GPU) or a
local Qwen model (`trex setup --with-qwen`; one extra GPU). You choose it with
`llm.profile` ([LLM access](docs/llm_access.md)).

## Quick Start

A first run on CD45, one of the seven benchmark targets in the asset bundle, with the
default method pool (BindCraft2, RFD4-Proteina, PXDesign, ProteinMPNN redesign and
canonical AF2 evaluation): one worker GPU, two hours and Claude Code. It checks the
installation end to end; it is not a benchmark. Run every command from the T-REX
checkout with the controller environment active (`source .venv-serving/bin/activate`)
and `ASSETS` and `RUNTIME` set as in Installation.

**1. Copy the example campaign** into a new campaign folder outside the checkout
(`trex prepare` refuses a checkout with uncommitted files) and add the CD45 structure
and your installation profile. Both folders below are created here; choose any paths:

```bash
STUDY_DIR=$HOME/trex-studies/cd45            # new campaign folder (your editable copy)
RUNS_ROOT=$HOME/trex-runs                     # new folder; each run gets a directory here
mkdir -p "$(dirname "$STUDY_DIR")" "$RUNS_ROOT"
cp -a examples/publication_campaign "$STUDY_DIR"
cp "$ASSETS/targets/bindcraft_targets/CD45.pdb" "$STUDY_DIR/"
cp installation.env "$STUDY_DIR/"            # backend paths written by trex setup
```

**2. Fill in the paths.** The run directory location in `campaign.yaml`; in
`installation.env`, the Claude Code path, a short temporary directory and the
BindCraft2 paths:

```bash
sed -i "s|/REPLACE/absolute/path/to/trex-runs|$RUNS_ROOT|" "$STUDY_DIR/campaign.yaml"
BC2="$(cd .. && pwd)/BindCraft2-d502f19a"     # next to T-REX and T-REX-assets
cat >> "$STUDY_DIR/installation.env" <<EOF
TREX_CLAUDE_BINARY=$(command -v claude)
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
its Slurm script. Replace the Slurm account, partition and GPU type with yours:

```bash
jq -s --arg path "$RUNTIME" --arg sha "$(sha256sum "$RUNTIME" | cut -d' ' -f1)" \
  '.[0] * .[1] | del(.notes) | .methods_runtime = {path: $path, sha256: $sha}' \
  "$STUDY_DIR/runtime_registry.json" "$STUDY_DIR/plugin_contracts.json" \
  > "$STUDY_DIR/runtime_registry.full.json"
RUN_DIR=$RUNS_ROOT/cd45-first-run
trex campaign profile --config "$STUDY_DIR/campaign.yaml"
trex prepare --config "$STUDY_DIR/campaign.yaml" \
  --runtime-registry "$STUDY_DIR/runtime_registry.full.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --runs-root "$RUNS_ROOT" --run-id cd45-first-run \
  --require-method bindcraft2 --require-method rfd4_proteina --require-method pxdesign \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account YOUR_SLURM_ACCOUNT --partition YOUR_GPU_PARTITION --gpu-type h100
```

It prints `"status": "prepared"` when the run directory is complete. Prepare never
reuses a run directory: after a failure, fix the cause and use a new `--run-id`.

**4. Launch.**

```bash
sbatch "$RUN_DIR/launch.sbatch"
```

Every step in detail, including site proxies for Claude Code:
[first run](docs/first_run.md). Stopping a run:
[monitor and stop](docs/running.md#monitor-and-stop). To change the run length, GPUs,
LLM or methods: [customize a campaign](docs/customize.md). Your own target:
[new target](docs/new_target.md). A new design method:
[adding a design method](docs/adding_methods.md).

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
