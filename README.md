# T-REX

**Target-adaptive Rescue–Explore–eXploit** allocates GPU time across de novo
protein-binder design methods. A Planner LLM proposes hypotheses and design jobs, a
Supervisor LLM decides which jobs to run, extend, stop or evaluate further, and
deterministic code validates every decision, runs the methods on Slurm GPU workers,
evaluates designs with one canonical AlphaFold2 protocol and keeps the GPU-hour
accounts. The objective is the number of **structurally unique strict successes
(SU)** per worker GPU-hour.

**Paper:** [Agentic campaign control for high-throughput de novo binder design](https://doi.org/10.64898/2026.09.22.753604).
Cite it as described in [CITATION.cff](CITATION.cff); credit the tools you use
([software references](docs/citations.md)).

| You want to | Go to |
|---|---|
| Understand the loop | [How T-REX works](#how-t-rex-works) |
| Try the analysis tools on CPU, without GPUs or an LLM | [CPU demo](#cpu-demo) |
| Run a first real campaign | [Install](#installation) → [LLM access](#llm-access) → [minimal first run on CD45](#minimal-first-run-cd45) |
| Read the results | [Results](#results) and [definitions](#definitions) |
| Use your own target, add a method or add secondary goals | [Extending T-REX](#extending-t-rex) |
| Upgrade from v1.0.0 (the paper version) | [What changed since v1.0.0](#what-changed-since-v100) |

## How T-REX works

```mermaid
flowchart LR
  C[campaign.yaml, target files, runtime registry] --> S[trex prepare: validate and freeze]
  S --> P[Planner LLM]
  E[Evidence and history] --> P
  P --> B[Build and check candidates]
  B --> U[Supervisor LLM]
  E --> U
  U --> Q[Controller checks budget and queues work]
  Q --> X[GPU workers run design methods]
  X --> V[Canonical AF2 evaluation, SU and GPU-hour accounting]
  V --> E
  E --> R[trex status / trex report / trex readout]
```

- **Planner** reads the evidence (results, costs, method descriptions, target
  context) and writes up to four hypothesis cards per call. Each card proposes
  concrete jobs: a method family, its parameters and, for redesign, the parent design.
- **Build and check** resolves method settings and parent references into candidates.
  Admission checks the Supervisor’s requested leases against the current budget before queueing work.
- **Supervisor** ranks the candidates and issues typed actions: `continue` (launch
  a candidate with a GPU-hour and time lease), `extend` (more GPU time for a running
  job), `stop` (end a running job) and `evaluate_more` (send more of a job's designs
  to canonical AF2, or request an optional observation). Stopping the whole
  campaign is left to the operator.
- **Workers** run one job per GPU. While the LLMs deliberate, a free worker can
  start an admitted AF2 evaluation or a funded generation job from the queue.
  If the queue empties, the controller can repeat the setup behind the most recent
  confirmed new SU once. While a decision is being made or a failed decision waits to
  retry, free workers with nothing queued can then take copies of setups that produced a confirmed new SU in the last two hours: four per
  setup, plus four more for each new SU one of its copies finds. Both are subject to the budget. Only completed canonical AF2
  evaluations count toward strict success and SU. See [dispatch order and eligibility](docs/running.md#controller-settings).

The LLMs cannot execute tools themselves. Every action is checked against the
budget ledger before it is committed; a rejected action commits nothing.

## CPU demo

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

## Installation

### Requirements

- Linux x86_64 with NVIDIA GPUs and Slurm. Recorded validation used NVIDIA H100 80 GB.
- Storage visible from both login and compute nodes for the checkout, environments,
  model weights and runs.
- For `trex setup`: `git`, `git-lfs`, `cmake`, a C++ compiler, `rustc` 1.68 or later
  and `uv` 0.11.1.
- On the GPU nodes: an NVIDIA driver compatible with CUDA 12.8. Serving a local Qwen
  model also needs a CUDA toolkit (`nvcc`); see [LLM access](#llm-access).
- Run the installer on a host with outbound network access for Git checkouts,
  package downloads and weights. A network-enabled login node can prepare the
  shared installation for the compute nodes.
- Allow about 120 GB for the core installation with the download ZIP retained.
  The ZIP is 44.8 GB and the extracted assets occupy about 52 GB. Allow additional
  space for optional methods and run outputs. See [asset storage](docs/assets.md#download-the-zip-from-google-drive).
- An LLM: a Claude subscription for Claude Code, or one additional GPU for a local
  Qwen model ([LLM access](#llm-access)).

### 1. Install backends, tools and weights

From a fresh clone (the run copies the checkout, so keep it a clean Git clone):

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/ml-struct-bio/T-REX.git
cd T-REX
python3 -m venv /absolute/path/to/uv-0.11.1          # a small venv only for uv
/absolute/path/to/uv-0.11.1/bin/python -m pip install 'uv==0.11.1'
export PATH="/absolute/path/to/uv-0.11.1/bin:$PATH"
uv run --locked --python 3.12.13 --extra assets trex setup \
  --asset-root /absolute/path/to/T-REX-assets
```

`pipx install 'uv==0.11.1'` works as well. A plain `python3 -m pip install uv` can
land in `~/.local/bin`, which is often not on `PATH`. Put the asset folder outside the
checkout (for example next to it): files inside the checkout make `trex prepare`
refuse it as having uncommitted changes.

**Caches and downloads.** By default uv and the build tools write under your home
directory. To keep them elsewhere, export these before `trex setup`, on storage that
compute nodes can read and preferably on the same filesystem as the checkout (uv
then hardlinks files into the environments instead of copying them):

| Variable | Default | Content |
|---|---|---|
| `UV_CACHE_DIR` | `~/.cache/uv` | uv package cache, about 20 GB |
| `UV_PYTHON_INSTALL_DIR` | `~/.local/share/uv/python` | uv's Python 3.12.13, the base interpreter of `.venv-serving` and the Complexa environment; must stay readable from compute nodes |
| `CARGO_HOME` | `~/.cargo` | Rust packages fetched while building Foldseek and MMseqs2 |
| `XDG_CACHE_HOME` | `~/.cache` | Other tool caches, such as pip and Hugging Face |

`trex setup` performs these steps and can be rerun after an interruption, as long as
the runtime overlay (next section) has not been applied yet:

1. Checks out the pinned [Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa),
   [BindCraft](https://github.com/martinpacesa/BindCraft), [Foldseek](https://github.com/steineggerlab/foldseek)
   and [MMseqs2](https://github.com/soedinglab/MMseqs2) revisions under `external/`
   and applies `external/patches/bindcraft-production.patch` to BindCraft. The
   BindCraft checkout only supplies the DSSP and DAlphaBall executables that
   Complexa uses; no BindCraft environment is installed.
2. Downloads the 44.8 GB asset ZIP from Google Drive (including Complexa,
   AF2 and ProteinMPNN weights, the Qwen3.6-27B-FP8 snapshot and seven benchmark
   target structures such as CD45), verifies every file's SHA256 and links the
   weights into the backend checkouts. Use `--asset-zip` for a ZIP you already
   downloaded. Setup always installs the whole bundle, including the Qwen snapshot
   (30.9 GB) and the BoltzGen cache (8.4 GB), which a Claude-only installation does
   not use. Contents and download alternatives: [assets](docs/assets.md).
3. Creates `.venv-serving` (Python 3.12.13, vLLM 0.19.0, T-REX itself). This is the
   controller environment used below.
4. Creates the Complexa/AF2/ProteinMPNN environment `external/Proteina-Complexa/.venv`.
5. Builds Foldseek and MMseqs2 into that environment.
6. Writes Complexa's runtime configuration (including the DSSP and DAlphaBall paths
   in the BindCraft checkout) and `installation.env` in the checkout:
   the [installation profile](docs/running.md#installation-profile) for
   `trex prepare` with the installed backend paths (`TREX_COMPLEXA_REPO`,
   `TREX_COMPLEXA_PYTHON`, `TREX_LEGACY_COMPLEXA_REPO`, `TREX_FOLDSEEK_BIN`,
   `TREX_MMSEQS_BIN`). A rerun regenerates it; setup never overwrites an
   `installation.env` it did not write.

Weights keep their upstream licences ([third-party tools](#third-party-tools-and-licences)).
For an existing installation, a step-by-step manual install or troubleshooting, see
[installation](docs/installation.md).

### 2. Controller environment

Run all `trex` commands below with the controller environment:

```bash
source .venv-serving/bin/activate
trex --help
python -m trex.runtime_overlays proteina_complexa external/Proteina-Complexa
```

The last command applies the reviewed runtime overlay to the Complexa checkout (it
records AF2 evaluation events and checkpoints; see the
[patch table](#third-party-tools-and-licences)) and prints `applied`, or
`already_applied` if it was applied before. `trex setup` does not apply it, and
`trex prepare` and a `trex design` launch refuse a checkout without it, so run it once after `trex setup` has
finished. Apply it last: once it is applied, a rerun of `trex setup` stops at step 4
because the Complexa checkout has tracked changes. Details:
[runtime overlays](docs/installation.md#runtime-overlays). To check the installation,
including the overlay, before using GPU time, see
[check the installation](docs/installation.md#check-the-installation).

`trex prepare` records the Python that runs it as the campaign's controller Python
(override with `--python`), so that interpreter must be visible from compute
nodes. Any environment with `python -m pip install -e .` from this checkout works
for Claude campaigns and for reading results; Python 3.10–3.12 is supported.

Optional extras: `.[qwen]` (pinned OpenAI-compatible client for local Qwen),
`.[assets]` (Google Drive download for `scripts/manage_assets.py`),
`.[diagnostics]` (PROPKA for optional pH diagnostics), `.[dev]` (pytest and build). The `providers` extra installs
API SDKs that campaigns do not use.

### 3. Optional method plugins

The minimal run below needs no plugin. Other generators are separate packages under
`plugins/`; install the ones you select into the controller environment and install
their native runtime as described in each README. For the nine-family run, prepare
the native runtime registry and target alignment for PXDesign as described in the
[full-pool example](examples/publication_campaign/README.md#prepare-the-full-method-pool).

| Family | Package | README |
|---|---|---|
| `bindcraft2` | `plugins/trex-bindcraft2` | [BindCraft2](plugins/trex-bindcraft2/README.md) |
| `rfd4_proteina` | `plugins/trex-rfd4-proteina` | [RFD4-Proteina](plugins/trex-rfd4-proteina/README.md) |
| `pxdesign` | `plugins/trex-pxdesign` | [PXDesign](plugins/trex-pxdesign/README.md) |
| `esmfold2_design`, `esmfold2_full`, `esmfold2_fast` | `plugins/trex-esmfold2` | [ESMFold2](plugins/trex-esmfold2/README.md) |
| `esmfold2_r_multichain` (observation only) | `plugins/trex-esmfold2-r` | [ESMFold2-R](plugins/trex-esmfold2-r/README.md) |
| `rfdiffusion3` | `plugins/trex-rfdiffusion3` | [RFdiffusion3](plugins/trex-rfdiffusion3/README.md) |
| `guideflip` | `plugins/trex-guideflip` | [GuideFlip](plugins/trex-guideflip/README.md) |
| `protenix_v2` (refilter) | `plugins/trex-protenix` | [Protenix](plugins/trex-protenix/README.md) |

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-bindcraft2
```

Run it with the controller environment active and uv 0.11.1 on `PATH` (as in step 1);
`.venv-serving` has no `pip`.

BindCraft2 is T-REX's supported BindCraft integration. The original BindCraft
(v1) is not built in; like any other method it can be added as a plugin
([adding methods](docs/adding_methods.md)).

Installing a plugin registers its Python adapter only. A plugin method also needs
an execution contract in the runtime registry, and a registry with any plugin
method must reference a `methods_runtime` file holding the native runtime entries
of the plugins that read one ([runtime registry](docs/running.md#runtime-registry)).

A generator that takes one binder length per launch declares
`"requires_exact_binder_length": true` and its inclusive native `length_range`
in its plugin manifest. PXDesign and ESMFold2 Design both use this contract.
A proposal can specify an integer, supply an inclusive pair, or omit the length.
The candidate builder samples a delegated length within the campaign search
range and the method's admissible bounds. It uses the campaign seed and proposal
identity so rebuilding the same proposal yields the same integer. The Supervisor
sees that integer and dispatch passes it to the adapter as `(L, L)`.

## LLM access

Choose one of the following profiles for a new campaign. API-key routing (Anthropic API,
Bedrock, Vertex, OpenAI or Gemini keys) is not supported: the Claude runner removes
`ANTHROPIC_*` variables from the CLI environment and campaign profiles reject
API-key providers.

| `llm.profile` | Model | Needs |
|---|---|---|
| `opus5_32k_medium` | Claude Opus 5 through Claude Code | Claude subscription login; no GPU |
| `sonnet55_32k_medium` | Claude Sonnet 5.5 through Claude Code | Claude subscription login; no GPU |
| `qwen_32k` | Local Qwen3.6-27B-FP8, thinking on | vLLM serving environment, weights, one GPU |
| `qwen_32k_nothink` | Local Qwen3.6-27B-FP8, thinking off (Planner temperature 0.2, Supervisor 0.0); the recommended Qwen profile | as above |

All four request at most 32,768 output tokens per call with a 600 s timeout; the
Claude profiles use medium effort.

**Claude Code.** Install Claude Code 2.1.284 or later
([official instructions](https://code.claude.com/docs/en/setup)), then run
`claude auth login`, choose your Claude subscription and check with
`claude auth status`. The login must be usable on the compute nodes (shared home
directory), or store a long-lived token file; compute nodes also need HTTPS access
to the Claude service. Set `run.llm_gpu: null`: every allocated GPU is then a
scientific worker. Details, proxies and the token file: [Claude Code CLI](docs/claude-cli.md).

**Local Qwen.** The run starts a vLLM server on one GPU of the same allocation that
is not a worker. Merge [qwen.fields.yaml](examples/publication_campaign/qwen.fields.yaml)
into your campaign: `run.llm_gpu` and `llm.server.gpu` name the serving GPU,
`llm.server.python` is the `.venv-serving` interpreter, `llm.server.model_path`
the Qwen3.6-27B-FP8 snapshot (`T-REX-assets/checkpoints/Qwen3.6-27B-FP8`),
`llm.server.model_manifest` the [model manifest](config/trex/qwen3_6_27b_fp8_model_manifest.json),
and `llm.base_url` a free local port (`http://127.0.0.1:PORT/v1`). The serving GPU
is not counted in the SU per GPU-hour denominator; report it separately.
`qwen.fields.yaml` also sets three workers, one serving GPU and 12 hours. For a
smaller run keep the GPU indices consecutive, for example `run.worker_gpus: ['0']`,
`run.llm_gpu: '1'`, `llm.server.gpu: '1'` and `run.charged_worker_gpus: 1`. The first
server start builds GPU kernels with `nvcc`: if `nvcc` is not on the compute nodes'
default `PATH`, add `CUDA_HOME=<CUDA toolkit directory>` to your installation profile.

## Minimal first run (CD45)

This run designs binders against CD45, one of the benchmark targets in the asset
bundle, with a small setup: one worker GPU (the minimum), a two-hour allocation,
Claude Code, and only built-in methods (Proteina-Complexa beam search,
ProteinMPNN redesign and the canonical AF2 evaluation). It needs the installation
above and a working `claude auth status`. Two hours on one GPU is an end-to-end
check of the installation, not a benchmark.

The example folder [examples/publication_campaign](examples/publication_campaign/README.md)
contains the campaign configuration and target descriptions. Step 1 adds the
CD45 structure from the asset bundle and the installation profile from your checkout.

| File | Content |
|---|---|
| `campaign.yaml` | Run shape, LLM profile, enabled methods and evaluation settings |
| `target.constraint.json` | Target ID `05_CD45`, chain `A`, hotspot `A1` |
| `target_residue_map.tsv` | Residue numbering of the 88-residue CD45 crop |
| `target.context.json` | Exact target sequence, its SHA256 and the SU-only objective |
| `common.template.json` | Canonical evaluation attempt cap and outage limit |
| `runtime_registry.json` | Execution contracts of the built-in Complexa modes and ProteinMPNN redesign |
| `installation.env.example` | Template for backend paths, the Claude Code path and `TMPDIR` |

**1. Copy the example outside the checkout and add the structure.** `trex prepare`
refuses a checkout with uncommitted changes, so keep your study files elsewhere.

```bash
STUDY_DIR="$HOME/trex-studies/cd45"
ASSETS=/absolute/path/to/T-REX-assets
mkdir -p "$(dirname "$STUDY_DIR")"
cp -a examples/publication_campaign "$STUDY_DIR"
cp "$ASSETS/targets/bindcraft_targets/CD45.pdb" "$STUDY_DIR/CD45.pdb"
cp installation.env "$STUDY_DIR/installation.env"   # written by trex setup
```

Without `trex setup`, copy `$STUDY_DIR/installation.env.example` to
`$STUDY_DIR/installation.env` instead of the last command and set each path to your
installation.

The bundled CD45 structure has SHA256
`ea9e068e7f44d29d51e05e639bb361015350e26b4efdf45a67f8fc62c624efaa`; the residue map
and context in the example match exactly this file.

**2. Fill in the paths.**

- `campaign.yaml`: set `run.archive_root` to an absolute directory for runs, for
  example `$HOME/trex-runs` written out in full.
- `installation.env`: `trex setup` wrote the backend paths. For Claude, add
  `TREX_CLAUDE_BINARY=` followed by the output of `command -v claude`, and
  for either provider set `TMPDIR=/tmp` or another directory of at most 73 characters, as in
  `installation.env.example`. If your compute nodes reach the Claude service only
  through an environment module (for example a site HTTPS proxy module), also set
  `TREX_CLAUDE_PROXY_MODULE` to that module; `launch.sbatch` loads it before the
  controller starts ([Claude Code CLI](docs/claude-cli.md)).

Nothing else needs to change for this run.

**3. Check the inputs and prepare the run.** Run from the checkout with the
controller environment active. `--runs-root` must equal `run.archive_root`.

```bash
RUNS_ROOT=/absolute/path/to/trex-runs   # the value of run.archive_root
RUN_ID=cd45-first-run
RUN_DIR="$RUNS_ROOT/$RUN_ID"
trex campaign profile --config "$STUDY_DIR/campaign.yaml"
trex prepare --config "$STUDY_DIR/campaign.yaml" \
  --runtime-registry "$STUDY_DIR/runtime_registry.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --runs-root "$RUNS_ROOT" --run-id "$RUN_ID" \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account YOUR_SLURM_ACCOUNT --partition YOUR_GPU_PARTITION --gpu-type h100
```

`trex campaign profile` prints the target identity (target ID, structure and
context hashes). It writes nothing for a YAML without a `variant` section. With
one that derives a definition (`target_goals`, or `su_only` while the YAML enables
a goal optimizer), it writes the derived definition files next to the YAML, as
`trex prepare` does (see [goals](docs/goals.md)). `trex prepare` copies the checkout into
`$RUN_DIR/source`, checks the target files and method contracts, records the
executables it will use, writes the run directory and verifies it with the copied
code. It prints `"status": "prepared"` and exits 0 when the run directory is
complete. If a check fails before the run directory exists (for example a missing
file, uncommitted changes in the checkout, or `--runs-root` different from
`run.archive_root`), prepare prints the reason and creates nothing; a later failure
writes the reasons to `$RUN_DIR/prepare_report.json`. Prepare never reuses a run
directory: after a failure, fix the cause and prepare again with a new `RUN_ID`, or
delete the failed run directory first. Backend and model availability are checked
when the job starts. Prepare records the exact Claude Code executable; if it changes
or is removed before the job starts, the job stops at launch and you prepare a new
run. `launch.sbatch` always requests `--gres=gpu:<type>:<count>`; set `--gpu-type` to
your cluster's GPU type name. `--provider-max-attempts` caps the number of LLM calls.

**4. Launch.**

```bash
sbatch "$RUN_DIR/launch.sbatch"
```

The job requests the worker GPUs (plus the serving GPU for Qwen) on one node for
`run.max_wall_hours`.

**5. Watch it** with `trex status "$RUN_DIR"` and `trex report "$RUN_DIR"`
([monitor](#monitor-and-stop)). **6. After the job ends**, compute the final count
on CPU ([results](#results)):

```bash
trex readout --run "$RUN_DIR"
python -m json.tool "$RUN_DIR/final_su.json" | head -40
```

**Scaling up.** With four allocated GPUs, Claude can use all four as workers. For
local Qwen use workers `['0', '1', '2']`, serving GPU `'3'` and
`run.charged_worker_gpus: 3`, as in [the Qwen fields](examples/publication_campaign/qwen.fields.yaml).
Set `run.max_wall_hours` to the desired duration in hours and request at least one
CPU per worker with `--cpus-per-task`. Add the other built-in Complexa search modes
(`complexa_best_of_n`, `complexa_fk_steering`, `complexa_mcts`) to
`run.enabled_families`; their contracts are already in `runtime_registry.json`.
For all nine generation and redesign methods plus canonical AF2, use the
[full method pool setup](examples/publication_campaign/README.md#prepare-the-full-method-pool).
It includes the four plugin execution contracts and checks that every requested method was selected.

## Configure a campaign

`campaign.yaml` (schema `trex.campaign`) defines a run; it references the target
files, the template and the target context. Installation paths stay in the
installation profile. Relative paths
resolve next to the YAML file. Fields you normally change:

| Field | Meaning |
|---|---|
| `run.archive_root` | Directory that holds run directories; equals `trex prepare --runs-root` |
| `run.worker_gpus` | Logical GPU indices of the workers; together with `run.llm_gpu` they must be `0..N-1` |
| `run.llm_gpu` | `null` for Claude; the serving GPU index for Qwen |
| `run.max_wall_hours` | Allocation length; also the Slurm `--time` |
| `run.seed` | Campaign seed |
| `run.enabled_families` | Methods the LLMs may use; must include `structure_refilter` |
| `llm.profile` | One of the [LLM profiles](#llm-access) |
| `llm.max_cost_usd` | `null`, or a ceiling on the provider-reported cost of LLM calls (Claude profiles only; refused for Qwen) |
| `execution.evaluation_tranche_size` | Unique sequences per launch reserved for canonical AF2 evaluation at launch, and the default size of later evaluation requests (1 in the publication example) |
| `execution.binder_length_limits` | Binder length search domain for all methods (`[10, 250]`) |
| `execution.binder_length_request` | Default binder length range requested from every generator unless a launch sets its own (`[lo, hi]`, or per method); also written into the Complexa target configuration (`[50, 120]`) |
| `execution.strict_thresholds` | Optional per-run strict cutoffs ([definitions](#strict-success)) |
| `execution.automatic_observation` | `null`, or optional cross-model predictions for new SU ([example](examples/publication_campaign/README.md#optional-cross-model-observations)) |
| `memory.target_context_path` | Target context JSON (sequence, objective, background claims) |

Keep the other `execution` and `policy` values of the example: they select the
current campaign profile (`structural_campaign`), the canonical evaluation
(`canonical_af2_structural`, `af2_refold`) and the structural-diversity profile
(`tm_score_0_6`), which fixes the SU and collapse Foldseek thresholds
(`policy.foldseek_su_tm_score`, `policy.foldseek_collapse_tm_score`) at TM-score 0.6. After a run is prepared, its inputs are frozen; to change
anything, prepare a new run.

Optional secondary goals (for example affinity or pH dependence), optional
optimizers and diagnostics are declared separately from the method pool; see
[goals and objectives](docs/goals.md).
Goals guide the LLMs but never change strict success or SU.

## Prepare and launch reference

`trex prepare` arguments, the run-directory layout, the runtime registry and the
optional certification path are described in
[preparing and running a campaign](docs/running.md). Common points:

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

## Results

### Final SU: `final_su.json`

`trex readout --run "$RUN_DIR"` reclusters every strict success of the archive on
CPU with the Foldseek binary bound at preparation and writes
`$RUN_DIR/final_su.json`. It exits 0 only for status `final_at_cutoff`.

| Field | Meaning |
|---|---|
| `status` | `final_at_cutoff`: the allocation closed with no evaluation or decision still running, and the archive is unchanged since; admitted evaluations that never started are left out as unmeasured (not as failures). `provisional_cutoff`: the cutoff record is missing (for example after `scancel`), not closed, or the archive changed after it; the count may change. `clustering_incomplete`: no count, because the Foldseek pass at `objective_tm` failed or did not cover every strict success (see `by_tm`). `unknown`: no count (see `unknown_reasons`) |
| `su` | **Headline SU**: number of Foldseek clusters of strict successes at `objective_tm` |
| `objective_tm` | The run's SU TM-score threshold (`policy.foldseek_su_tm_score`) |
| `run_su_per_allocated_worker_gpu_h_total` | **Headline rate**: `su` / `allocated_worker_gpu_h_total` |
| `allocated_worker_gpu_h_total` | Denominator in worker GPU-hours ([definition](#gpu-hour-denominator)) |
| `by_tm` | SU at TM 0.5, 0.6 and 0.8 (sensitivity sweep), with clustering status and coverage |
| `strict_canonical_L_rows` | Number of strict successes clustered |
| `denominator` | Elapsed wall hours, worker GPU count and their source |
| `last_live_tick` | Last SU count the controller saw during the run |

Use `su` and `run_su_per_allocated_worker_gpu_h_total` from a `final_at_cutoff`
readout as the result of a run. `trex status` and `trex-analyze summary` show the
live value during the run.

### Export structures

```bash
trex export "$RUN_DIR" --n 100 --foldseek-binary /path/to/foldseek --mmseqs-binary /path/to/mmseqs
```

This writes `<archive>_best100_export/` beside the archive with `manifest.csv`,
`manifest.json` and copied structures in `pdbs/`. It ranks every strict success by
a strict-margin score (`production_quality`) and keeps the top N, so near-duplicate
structures can appear. Manifest columns:

| Column | Meaning |
|---|---|
| `rank`, `result_id`, `target_id` | Rank and identifiers |
| `method_family`, `generating_family` | Evaluating family and the method that generated the design |
| `binder_sequence`, `molecule_key`, `sequence_status` | Binder sequence, checked against the recorded molecule key |
| `production_quality` | Ranking score |
| `pLDDT`, `iPAE`, `binder_scRMSD` | Canonical strict metrics ([definitions](#strict-success)) |
| `iptm` | ipTM of the canonical AF2 evaluation |
| `ipTM`, `min_ipae`, `avg_ipsae`, `interface_contact_loss` | Additional values when recorded; `ipTM` comes from the older AF2 refold scoring path, not from the canonical evaluation |
| `structure_bin`, `strict_sequence_cluster_id` | Foldseek structure cluster and MMseqs2 sequence cluster (only from a successful clustering pass) |
| `binder_chain`, `target_chains`, `output_chain_identity` | Chain roles in the exported structure |
| `campaign_scoring_protocol`, `scoring_protocol_id`, `scoring_protocol_status`, `scoring_protocol_sha256`, `scoring_input_sha256`, `scoring_seed` | Evaluation provenance |
| `src_pdb`, `dst_pdb` | Source structure and exported copy |

`--no-dedup` skips clustering; `--out-dir` and `--overwrite` control the destination.

### Diverse panel and other tools

```bash
trex-panel --archive-root "$RUN_DIR/archive" --target-id 05_CD45 --panel-size 8 \
  --foldseek-binary /path/to/foldseek --mmseqs-binary /path/to/mmseqs > panel.json
```

`trex-panel` selects at most one design per structure cluster. `trex-analyze
validate|summary|trace|schema`, `trex-provenance` and the archive files are
described in [outputs and analysis](docs/outputs-and-analysis.md).

## Definitions

### Strict success

A design is a **strict success** when its canonical AF2 evaluation passes all three
cutoffs ([`structural_baseline.yaml`](trex/data/config/evaluation/structural_baseline.yaml),
[`success_criteria.py`](trex/success_criteria.py)):

| Metric | Cutoff | Definition |
|---|---|---|
| `pLDDT` | ≥ 90 | Mean pLDDT (0–100) over binder residues |
| `iPAE` | ≤ 7/31 (≈ 0.226) | Mean of the target→binder and binder→target PAE blocks, divided by 31 Å |
| `binder_scRMSD` | < 1.5 Å | Cα RMSD between the predicted and the designed binder after superposing the binder onto itself |

Both structural profiles, the default `canonical_af2_structural` and
`canonical_af2_binder_aligned`, measure `binder_scRMSD` after superposing the binder
onto itself, as the Proteina-Complexa benchmark does; the RMSD after superposing the
target is recorded as a diagnostic. Under the default profile a Complexa design's value
comes from the prediction of Complexa's own AF2 check (its runtime overlay records the
predicted binder Cα coordinates).

A missing or out-of-range metric never passes. Near misses are reported to the
LLMs as evidence but earn no credit. Under the default profile, a near miss is a
complete result that is not strict and has at most one metric beyond its near-pass
margin (5 pLDDT, 0.05 iPAE or 0.3 Å), by at most ten margins; every other metric
passes or misses by at most its margin. Under `canonical_af2_binder_aligned`, every
metric passes or misses by at most its margin. A
campaign may set other cutoffs in `execution.strict_thresholds`; the run records
them and results are comparable only under the same thresholds. Native scores of
the design methods never count.

### Canonical AF2 evaluation

Designs admitted for canonical evaluation are re-predicted by the `structure_refilter` family
([`af2_protocol.py`](trex/af2_protocol.py), [`af2_refilter_runner.py`](trex/af2_refilter_runner.py)):
ColabDesign's AF2 binder protocol with one AlphaFold-Multimer v3 model,
3 recycles, bfloat16, a single sequence per chain (no MSA), dropout off, and the
designed complex as the initial guess (the designed binder as a template with
inter-chain template information removed). Designs from every method are evaluated
this way, with one exception under the default profile: a Complexa design is judged by
Complexa's own AF2 check, which Complexa runs on each design with one AlphaFold-Multimer
v3 model, 3 recycles and the designed complex as the initial guess (settings pinned at
launch), on the same three metrics and cutoffs. Such a launch reserves no separate
canonical evaluation.
Under the default profile, each canonical evaluation uses an AF2 seed and one of the five
AlphaFold-Multimer models (`model_1_multimer_v3` to `model_5_multimer_v3`), both derived
from its evaluation ID and the campaign seed ([`trex/backends/af2.py`](trex/backends/af2.py),
[`trex/af2_models.py`](trex/af2_models.py)); a retry keeps both. A Complexa launch uses the
model derived from its launch ID and the campaign seed. The canonical evaluation of a Proton
paired arm, and its evaluator-seed calibration repeats, use the model of the parent's canonical
evaluation, so a paired comparison holds the model fixed. The model is drawn uniformly, is
not a launch setting and is not shown to the LLMs. Each result records its model (`af2_model_name`), and `final_su.json`
counts strict results per model. A Complexa result whose AF2 receipt names another model
than the launch requested keeps the model that ran and is flagged (`af2_model_mismatch`,
also counted in `final_su.json`). Other profiles and optional observations use
`model_1_multimer_v3`; optional observations use seed 0. The methods' other
scores are kept only as diagnostics. Only completed canonical evaluations and, for
Complexa designs, Complexa's own AF2 check can earn strict-success credit.
Each evaluation attempt is limited by
`canonical_evaluation_attempt_cap_s` in `common.template.json` (180 s;
`trex prepare --l-attempt-cap-s` overrides it and the override is recorded). An
evaluation is retried once, and only after a transient failure.

### Structurally unique successes (SU)

SU is the number of clusters when all strict successes of a run are clustered with
Foldseek `easy-cluster` on the binder chain alone, with `--alignment-type 1`
(TM-align), `--tmscore-threshold <TM>`, `--min-seq-id 0.0`, `--cov-mode 0` and one
thread ([`foldseek_clusterer.py`](trex/foldseek_clusterer.py), [`final_su.py`](trex/final_su.py)).
The TM threshold is `policy.foldseek_su_tm_score` (0.6). If clustering does not
cover every strict success, no SU is reported (not a lower number).

### GPU-hour denominator

`allocated_worker_gpu_h_total` = wall time of the run's Slurm allocations (from each
job's start to the campaign stop or allocation cutoff, including startup and worker
cleanup, summed over resubmissions) × number of worker GPUs. Idle worker time, canonical evaluation and optional observations are
included; the Qwen serving GPU and CPU-only readout are not.

## Extending T-REX

**Your own target.** Prepare a PDB, a constraint JSON, a residue map and a target
context, then copy the CD45 example and point it at them:
[configure a new target](docs/new_target.md).

**A new design method.** A method is a plugin package under `plugins/` with a
`trex.backends` entry point, enabled per campaign with an execution contract.
[Adding a design method](docs/adding_methods.md) builds a complete toy plugin:

```bash
trex-backend init --package --family my_method \
  --executable /path/to/native-cli --out-dir plugins/trex-my-method
# fill in method.json and adapter.py, commit, then:
uv pip install --python "$(command -v python)" -e plugins/trex-my-method
trex-backend list | grep my_method
# add my_method to run.enabled_families, and its execution contract and native
# runtime entry (methods_runtime) to the runtime registry
```

**Secondary goals.** The objective stays SU per worker GPU-hour; goals such as
affinity guide the LLMs without changing SU.
[Goals and objectives](docs/goals.md) covers goals, diagnostics, goal-scoped claims
and how to inspect what the LLMs receive:

```yaml
# campaign.yaml (goals.json: [{"id": "human_affinity", "description": "..."}])
variant:
  selected: target_goals          # su_only runs the same study without goals
  target_goals:
    secondary_goals: goals.json
```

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
  ([adding methods](docs/adding_methods.md)).
- **Evaluation.** Strict success comes from one AF2 evaluation per design: the
  canonical AF2 protocol for designs admitted for evaluation, or Complexa's own AF2
  check for Complexa designs under the default profile
  ([canonical AF2 evaluation](#canonical-af2-evaluation)).
- **Results.** `trex readout` reclusters all strict successes after a run and writes
  `final_su.json` (SU, SU per worker GPU-hour, a TM-score sweep and a final or
  provisional status). `trex report` writes an HTML/JSON snapshot of a run, and the
  prompts a run sent are saved in its archive.
- **Targets and goals.** A campaign names its own target files (structure,
  constraints, residue map, target context with the exact sequence). Optional
  secondary goals guide the LLMs but never change strict success or SU.
- **Scheduling.** While the LLMs deliberate, free workers can start queued AF2
  evaluations and design launches that were already approved; when that queue is
  empty, the controller can repeat the setup behind the most recent new SU once and,
  while a decision is being made or a failed decision waits to retry, fill free
  workers with copies of setups that produced a new SU in the last two hours. The
  LLMs see the worker capacity expected
  until the next decision, and standby offers are capped at twice the worker count.
  The Foldseek clustering that runs before each decision and the structural-root
  clustering run in parallel, each with up to 8 threads (half of the CPUs). If
  planning fails repeatedly, approved work keeps running, planning is retried with a
  growing delay (up to 15 minutes) and the run records
  `planning_fault.json`. The effect of these changes on GPU idle time is still being
  measured.
- **Installation.** `trex setup` installs one design environment (Complexa, AF2,
  ProteinMPNN) and the LLM serving environment, and writes `installation.env` for
  `trex prepare`.

**Upgrading from v1.0.0.** v1.0.0 campaign files and commands do not run unchanged:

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

## Third-party tools and licences

T-REX's MIT licence covers this repository only. Each tool and model keeps its own
licence; check it before installing, using or redistributing. Licences are given
below only where this repository records them; otherwise see the upstream licence.

| Tool | Upstream | Licence |
|---|---|---|
| Proteina-Complexa | [NVIDIA-BioNeMo/Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa) | Code: Apache-2.0. Weights: NVIDIA Open Model License (keep the checkpoint `LICENSE` and `Notice`) |
| AlphaFold2 / AlphaFold-Multimer parameters | [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold) | Parameters: CC BY 4.0 |
| ColabDesign | [sokrypton/ColabDesign](https://github.com/sokrypton/ColabDesign) | See the upstream licence |
| ProteinMPNN | [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | Weights: MIT |
| BindCraft | [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft) | Code: MIT. `trex setup` uses only its bundled DSSP and DAlphaBall executables (for Complexa) |
| BindCraft2 | [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2) | BindCraft2 Source-Available License (Hosting-Restricted): offering it, or a service built on it, to third parties as a hosted service needs a separate commercial licence |
| RFD4-Proteina | [RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) | See the upstream licence |
| RFdiffusion3 (Foundry) | [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry) | See the upstream licence |
| PXDesign, PXDesignBench | [bytedance/PXDesign](https://github.com/bytedance/PXDesign) | PXDesignBench code: Apache-2.0. PXDesign: see the upstream licence |
| Protenix | [bytedance/Protenix](https://github.com/bytedance/Protenix) | See the upstream licence |
| ESMFold2, ESM-C | [Biohub/esm](https://github.com/Biohub/esm) | See the upstream licence |
| Boltz-2 | [jwohlwend/boltz](https://github.com/jwohlwend/boltz) | See the upstream licence |
| BoltzGen (model cache in the asset ZIP; not used by T-REX campaigns) | [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen) | Weights: MIT |
| ArcRefine | [ken-osumi/ArcRefine](https://github.com/ken-osumi/ArcRefine) | PolyForm Noncommercial 1.0.0 for FoldArc-authored code; commercial use needs permission from FoldArc |
| Proton-PottsMPNN | [christian-creator/ProtonPottsMPNN](https://github.com/christian-creator/ProtonPottsMPNN) | See the upstream licence |
| GuideFlip | see its [plugin README](plugins/trex-guideflip/README.md) | See the upstream licence |
| Foldseek | [steineggerlab/foldseek](https://github.com/steineggerlab/foldseek) | See the upstream licence |
| MMseqs2 | [soedinglab/MMseqs2](https://github.com/soedinglab/MMseqs2) | See the upstream licence |
| PROPKA (`diagnostics` extra) | PyPI package `propka` 3.5.1 | See the upstream licence |
| Qwen3.6-27B-FP8 | [Hugging Face snapshot](https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/ec4160bf26124fa57e6451d070ee0c459a36d5b7) | Weights: Apache-2.0 |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm) | See the upstream licence |
| Claude Code | [code.claude.com](https://code.claude.com/docs/en/setup) | Anthropic's terms for your subscription |

The processed benchmark target structures come from the pinned Complexa data tree
(recorded licence CC BY 4.0); cite the original depositions. Research references
are in [docs/citations.md](docs/citations.md).

**Modified upstream files (Apache License 2.0, Section 4(b)).** The patches in
`external/patches/` (packaged as `trex/data/external/patches/`) modify upstream
source when `trex setup`, `scripts/setup_complexa_env.py` or a runtime overlay
(`python -m trex.runtime_overlays`) applies them. Files changed by them are
modified by the T-REX authors and remain under their upstream licences. Base
commits are recorded in [runtime_overlays.json](config/reproducibility/runtime_overlays.json)
and [production_stack.json](config/reproducibility/production_stack.json).

| Patch | Upstream (licence) | Base commit | Change |
|---|---|---|---|
| `proteina_complexa-runtime-v2.patch` | Proteina-Complexa (Apache-2.0) | `5ae24b055d828918296f2aad63616b1f4cc0e491` | Records AF2 evaluation events, checkpoints and each AF2 receipt's predicted binder Cα coordinates in `src/proteinfoundation/` |
| `complexa-dependencies.patch` | Proteina-Complexa (Apache-2.0) | `5ae24b055d828918296f2aad63616b1f4cc0e491` | Dependency pins in `pyproject.toml` |
| `bindcraft-production.patch` | BindCraft (MIT) | `b971db42ba6e091afab63ccb30ae02215150a990` | Executable mode bits of `functions/DAlphaBall.gcc` and `functions/dssp` |
| `pxdesignbench-gpu-binding-v1.patch` | PXDesignBench (Apache-2.0) | `f6d0d72496c23ca1374df5943754f3454ae8c549` | Resolves child-process CUDA indices through the inherited visible-device list (`pxdbench/tools/base.py` and its callers) |

## Citation, licence and contributing

- Citation: [CITATION.cff](CITATION.cff), or:

  ```bibtex
  @article{jeon2026agentic,
    title={Agentic campaign control for high-throughput de novo binder design},
    author={Jeon, Minkyu and Song, Jinyeop and Kim, Jina and Zhong, Ellen D.},
    journal={bioRxiv},
    year={2026},
    doi={10.64898/2026.09.22.753604},
    publisher={Cold Spring Harbor Laboratory}
  }
  ```
- T-REX code uses the [MIT licence](LICENSE). The two PXDesignBench regression
  fixtures retain their [upstream Apache-2.0 licence](trex/tests/fixtures/pxdesignbench_gpu/LICENSE).
- Contributing and tests: [CONTRIBUTING.md](CONTRIBUTING.md). Reproducibility
  notes: [docs/reproducibility.md](docs/reproducibility.md). Security:
  [SECURITY.md](SECURITY.md).
