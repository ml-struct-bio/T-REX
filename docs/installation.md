# Installation

The [README](../README.md#installation) gives the short version. This page lists the
requirements, what `trex setup` does, and the same steps individually, for an
existing installation or for troubleshooting. Software versions are recorded in
[reproducibility](reproducibility.md).

## Requirements

- Linux x86_64 with NVIDIA GPUs and Slurm. Recorded validation used NVIDIA H100 80 GB.
- Storage visible from both login and compute nodes for the checkout, environments,
  model weights and runs.
- For `trex setup`: `git`, `git-lfs`, `cmake`, a C++ compiler, `rustc`, `jq`, `curl`, conda,
  `uv` 0.11.1 and a CUDA 12 toolkit with `nvcc` (`--cuda-home`; PXDesign compiles its
  kernels with it).
- On the GPU nodes: an NVIDIA driver compatible with CUDA 12.8 (CUDA 13 for the default
  RFD4-Proteina install; [its guide](../plugins/trex-rfd4-proteina/DETAILS.md#native-environment)
  has a CUDA 12 route). Serving a local Qwen model also needs a CUDA toolkit (`nvcc`;
  [below](#controller-and-serving-environment)).
- Run the installer on a host with outbound network access for Git checkouts,
  package downloads and weights. A network-enabled login node can prepare the
  shared installation for the compute nodes.
- An LLM: one additional GPU for the local Qwen4 model (the example's default; a driver
  for CUDA 13), or a Claude subscription for Claude Code ([LLM access](llm_access.md)).

Install Git and Git LFS on login and compute nodes; backend revision checks run Git
and may need its LFS filter. Keep the checkout, environments and their base Python
interpreters on storage that compute nodes can read.

## What `trex setup` does

From a fresh clone (the run copies the checkout, so keep it a clean Git clone):

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/ml-struct-bio/T-REX.git
cd T-REX
python3 -m venv /absolute/path/to/uv-0.11.1          # a small venv only for uv
/absolute/path/to/uv-0.11.1/bin/python -m pip install 'uv==0.11.1'
export PATH="/absolute/path/to/uv-0.11.1/bin:$PATH"
uv run --locked --python 3.12.13 trex setup \
  --asset-root /absolute/path/to/T-REX-assets \
  --cuda-home /absolute/path/to/cuda-12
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
| `UV_PYTHON_BIN_DIR` | `~/.local/bin` | `python3.12` link written by the RFD4-Proteina setup |
| `CARGO_HOME` | `~/.cargo` | Rust packages fetched while building Foldseek and MMseqs2 |
| `XDG_CACHE_HOME` | `~/.cache` | Other tool caches, such as pip and Hugging Face |
| `CONDA_PKGS_DIRS` | `~/.conda/pkgs` | conda packages for the PXDesign environment |

`trex setup` performs these steps, refuses to overwrite files it did not create, and
can be rerun after an interruption:

1. Checks out the pinned [Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa),
   [BindCraft](https://github.com/martinpacesa/BindCraft), [Foldseek](https://github.com/steineggerlab/foldseek)
   and [MMseqs2](https://github.com/soedinglab/MMseqs2) revisions under `external/`
   and applies `external/patches/bindcraft-production.patch` to BindCraft
   ([backend sources](#backend-sources)).
2. Downloads the core assets from their pinned upstream sources: the
   Complexa checkpoints, the AF2 and ProteinMPNN (vanilla and soluble) weights and the seven benchmark target structures
   such as CD45. It verifies every file's SHA256 and links the weights into the
   backend checkouts. `--with-qwen4` also downloads the Qwen4-35B-A3B-FP8 snapshot (the
   README default LLM) and `--with-qwen` the Qwen3.6-27B-FP8 snapshot from Hugging Face; only
   the local Qwen profiles need them. `--asset-zip`
   imports the same files from a site mirror ZIP instead. Contents, sources and
   mirrors: [assets](assets.md).
3. Creates `.venv-serving` (Python 3.12.13, vLLM 0.19.0, T-REX itself and the
   [ProteinMPNN plugin](../plugins/trex-proteinmpnn/README.md)). This is the
   controller environment used below. With `--with-qwen4` it also creates
   `.venv-serving-qwen4`, the serving environment of Qwen4.
4. Creates the Complexa/AF2/ProteinMPNN environment `external/Proteina-Complexa/.venv`.
5. Builds Foldseek and MMseqs2 into that environment.
6. Writes Complexa's runtime configuration (including the DSSP and DAlphaBall paths
   in the BindCraft checkout) and `installation.env` in the checkout:
   the [installation profile](#installation-profile) for
   `trex prepare` with the installed backend paths, the BindCraft2 paths and `TMPDIR=/tmp`.
   A rerun regenerates it; setup never overwrites an
   `installation.env` it did not write.
7. Applies the reviewed Complexa [runtime overlay](#runtime-overlays).
8. Installs the default-pool plugins BindCraft2, RFD4-Proteina and PXDesign next to the
   checkout with [install_default_pool.sh](../scripts/install_default_pool.sh) (the steps of
   their READMEs; existing downloads are kept) and writes `../methods_runtime.json`.

Weights keep their upstream licences ([third-party tools](third_party.md)).
To check the installation before using GPU time, see
[check the installation](#check-the-installation).

## Using the controller environment

Run all `trex` commands with the controller environment:

```bash
source .venv-serving/bin/activate
trex --help
```

`trex prepare` records the Python that runs it as the campaign's controller Python
(override with `--python`), so that interpreter must be visible from compute
nodes. Any environment with `python -m pip install -e . -e plugins/trex-proteinmpnn` from this checkout works
for Claude campaigns and for reading results; Python 3.10–3.12 is supported.

Optional extras: `.[qwen]` (pinned OpenAI-compatible client for local Qwen),
`.[diagnostics]` (PROPKA for optional pH diagnostics), `.[dev]` (pytest and build). Method plugins are installed separately
([plugins](plugins.md)).

The sections below install the same components one at a time.

## Controller and serving environment

On Linux x86_64, use an NVIDIA driver compatible with PyTorch 2.10.0's CUDA 12.8
build and a C++ compiler. To serve a local Qwen model, the serving GPU node also
needs a CUDA toolkit (`nvcc`): FlashInfer builds kernels on its first run. Load your
site's CUDA module or add `CUDA_HOME=<CUDA toolkit directory>` to your installation
profile. PXDesign also needs one ([its guide](../plugins/trex-pxdesign/README.md)). The other steps on this
page do not need `nvcc`.

From the T-REX checkout:

```bash
uv --version  # must report uv 0.11.1
uv venv --python 3.12.13 .venv-serving
uv pip sync --python .venv-serving/bin/python \
  config/trex/serving_requirements.lock.txt
uv pip install --python .venv-serving/bin/python --no-deps -e .
uv pip install --python .venv-serving/bin/python --no-deps -e plugins/trex-proteinmpnn
uv pip check --python .venv-serving/bin/python
```

This environment pins vLLM 0.19.0 and PyTorch 2.10.0 and contains T-REX itself. Use
it as the controller environment and as `llm.server.python` for local Qwen. The
[profile manifest](../config/reproducibility/serving_environment.json) records the
Python version, lock hash and validation scope.

## Backend sources

From the T-REX root, fetch the pinned backend checkouts:

```bash
mkdir -p external
export GIT_LFS_SKIP_SMUDGE=1
git clone https://github.com/NVIDIA-BioNeMo/Proteina-Complexa external/Proteina-Complexa
git -C external/Proteina-Complexa checkout 5ae24b055d828918296f2aad63616b1f4cc0e491
git clone https://github.com/martinpacesa/BindCraft external/BindCraft
git -C external/BindCraft checkout b971db42ba6e091afab63ccb30ae02215150a990
git -C external/BindCraft apply "$PWD/external/patches/bindcraft-production.patch"
unset GIT_LFS_SKIP_SMUDGE
```

The checkpoints come from the asset bundle, so these commands skip the Git LFS
downloads. The BindCraft checkout is only the source of its bundled DSSP and
DAlphaBall binaries: the patch sets their executable permissions, and `trex setup`
points Complexa's `UV_DSSP_EXEC` and `UV_SC_EXEC` (and `DSSP_EXEC`, `SC_EXEC`) at them.
No BindCraft environment is installed.

The same Complexa checkout supplies the AF2 (ColabDesign) and ProteinMPNN source
used for canonical evaluation and redesign. Revision preflight checks its
`community_models/colabdesign/` and `community_models/ProteinMPNN/` trees and rejects
tracked changes in them.

## Complexa, AF2 and ProteinMPNN environment

From the T-REX root:

```bash
python scripts/setup_complexa_env.py \
  --repo external/Proteina-Complexa --env external/Proteina-Complexa/.venv
```

This requires `uv` 0.11.1. It checks the backend revision, applies
`external/patches/complexa-dependencies.patch` (dependency metadata), installs the
locked dependencies and the local ColabDesign, and checks imports and the Complexa
CLI. It refuses to replace an environment it did not create. The
[profile](../config/reproducibility/complexa_environment.json) records source
revisions, lock hashes and validation scope. The interpreter of this environment
(`TREX_COMPLEXA_PYTHON`) runs generation, AF2 evaluation and ProteinMPNN.

Create and fill Complexa's runtime configuration:

```bash
(cd external/Proteina-Complexa && source .venv/bin/activate && complexa init)
```

Edit `external/Proteina-Complexa/.env`: set `LOCAL_CODE_PATH` to the absolute
path of the Complexa checkout (`external/Proteina-Complexa`), `LOCAL_DATA_PATH` to
the absolute `T-REX-assets/targets` directory, `LOCAL_CHECKPOINT_PATH` to the
`ckpts` directory of the Complexa checkout
(`/absolute/path/to/T-REX/external/Proteina-Complexa/ckpts`, where
`manage_assets.py configure` links the checkpoints; not a directory of the asset
root), and `UV_FOLDSEEK_EXEC`,
`UV_MMSEQS_EXEC` and `UV_DSSP_EXEC` to absolute executable paths (`UV_SC_EXEC` only
for the optional shape-complementarity reward). Then generate `env.sh`, which T-REX
sources before generation:

```bash
(cd external/Proteina-Complexa && source .venv/bin/activate && complexa init uv)
```

After [connecting the assets](assets.md#connect-assets-to-backend-checkouts), check
the environment inside a GPU allocation:

```bash
external/Proteina-Complexa/.venv/bin/python scripts/check_complexa_env.py \
  --repo external/Proteina-Complexa --gpu \
  --checkpoint-root /absolute/path/to/T-REX-assets/checkpoints \
  --report /absolute/path/outside/the/checkout/complexa-check.json
```

Keep the report outside the checkout: an untracked file in the checkout makes
`trex prepare` refuse to prepare a run.

This checks PyTorch and JAX on the GPU, AF2 parameter loading and loading the
Complexa generator and autoencoder. It does not generate a binder. Without `--gpu`
and `--checkpoint-root` it checks dependencies and imports only.

## Runtime overlays

`trex setup` applies the reviewed Complexa runtime overlay (step 7, before the default-pool plugins). It runs
the same command you can run yourself after a manual installation, from the T-REX
root with the controller environment:

```bash
python -m trex.runtime_overlays proteina_complexa external/Proteina-Complexa
```

The Complexa overlay changes files in `src/proteinfoundation/` to record AF2 evaluation
events, checkpoints and, in each AF2 receipt, the predicted binder Cα coordinates (see the
[patch table](third_party.md#modified-upstream-files)); Complexa's reward and search are
unchanged. The command refuses a checkout with other changes to those files and prints
`applied` or `already_applied`.

Revision preflight compares these files with the
reviewed hashes in [campaign_stack.json](../config/reproducibility/campaign_stack.json),
so it fails until the overlay is applied. `trex prepare`, `trex campaign preflight` and
`trex design` (except `--dry-run`) always run it; `trex-validate` runs it with
`--verify-backend-revisions`. In a manual installation, apply the overlay after
`scripts/setup_complexa_env.py`, which refuses a Complexa checkout with tracked
changes other than the dependency patch and a fully applied runtime overlay. The PXDesign plugin's PXDesignBench overlay
is described in its [README](../plugins/trex-pxdesign/README.md).

## Checkpoints and targets

The [asset guide](assets.md) downloads, verifies and links every checkpoint:

```bash
python scripts/manage_assets.py fetch --root /absolute/path/to/T-REX-assets
python scripts/manage_assets.py verify --root /absolute/path/to/T-REX-assets
```

The launcher resolves these checkpoints relative to the backend trees; the
locations must contain the files or links to them (`manage_assets.py configure`
creates the links):

| Asset | Required location |
| --- | --- |
| Complexa generator | `$TREX_COMPLEXA_REPO/ckpts/complexa.ckpt` |
| Complexa autoencoder | `$TREX_COMPLEXA_REPO/ckpts/complexa_ae.ckpt` |
| AF2 parameters | `$TREX_LEGACY_COMPLEXA_REPO/community_models/ckpts/AF2/` |
| ProteinMPNN weights | `$TREX_LEGACY_COMPLEXA_REPO/community_models/ProteinMPNN/vanilla_model_weights/` |
| SolubleMPNN weights | `$TREX_LEGACY_COMPLEXA_REPO/community_models/ProteinMPNN/soluble_model_weights/` |
| Qwen4 model snapshot (`--with-qwen4`) | `T-REX-assets/checkpoints/Qwen4-35B-A3B-FP8` (referenced by `llm.server.model_path`) |
| Qwen3.6 model snapshot (`--with-qwen`) | `T-REX-assets/checkpoints/Qwen3.6-27B-FP8` (referenced by `llm.server.model_path`) |

File names, sizes and SHA256 hashes are recorded in
[af2_parameters_manifest.json](../config/reproducibility/af2_parameters_manifest.json)
and [proteinmpnn_weights_manifest.json](../config/reproducibility/proteinmpnn_weights_manifest.json).

The CD45 structure used by the [example](../examples/publication_campaign/README.md)
is `T-REX-assets/targets/bindcraft_targets/CD45.pdb`. The target
registry and hashes are in [registry.json](../config/targets/registry.json) and
[assets.sha256.json](../config/targets/assets.sha256.json).

## Foldseek, MMseqs2 and Qwen

Install [Foldseek](https://github.com/steineggerlab/foldseek) and
[MMseqs2](https://github.com/soedinglab/MMseqs2) at the recorded revisions
`8dc75c74ad0eddab73cfd905963d13bf74dc012b` and
`76da68ad7577378410c075049e18666fcc94f8d1` (`trex setup` builds them into
`external/Proteina-Complexa/.venv/bin/`). Foldseek is required for SU; MMseqs2
provides sequence clustering for export and panels. Foldseek and MMseqs2 need an AVX2 CPU.

For local Qwen4, `trex setup --with-qwen4` downloads the snapshot
([LLM access](llm_access.md#local-qwen4-example-default)). For Qwen3.6, `trex setup --with-qwen` downloads the
[Qwen3.6-27B-FP8 snapshot](https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/ec4160bf26124fa57e6451d070ee0c459a36d5b7).
To download it separately, from the serving environment:

```bash
hf download Qwen/Qwen3.6-27B-FP8 \
  --revision ec4160bf26124fa57e6451d070ee0c459a36d5b7 \
  --local-dir /absolute/path/to/Qwen3.6-27B-FP8
```

The run starts vLLM on the serving GPU with the campaign's `llm.server` settings
(the example uses `max_model_len` 131072 and GPU memory utilization 0.9). The first
start compiles GPU kernels and can take several minutes; the server log is saved in
the run archive. Both local Qwen examples enable multi-token prediction with
`llm.server.mtp: true`.
Set `mtp: false` or omit the key for standard decoding.

## Installation profile

`trex setup` writes `.env.assets` (asset and checkout paths) and `installation.env`
in the checkout. `trex prepare --installation-profile` reads an installation
profile, not `.env.assets`. `installation.env` is one, with the backend paths setup
installed:

| Key | Path |
|---|---|
| `TREX_COMPLEXA_REPO`, `TREX_LEGACY_COMPLEXA_REPO` | `<checkout>/external/Proteina-Complexa` |
| `TREX_COMPLEXA_PYTHON` | `<checkout>/external/Proteina-Complexa/.venv/bin/python` |
| `TREX_FOLDSEEK_BIN`, `TREX_MMSEQS_BIN` | `<checkout>/external/Proteina-Complexa/.venv/bin/foldseek`, `.../mmseqs` |
| `TREX_BINDCRAFT2_REPO`, `TREX_BINDCRAFT2_PYTHON`, `TREX_BINDCRAFT2_AF2_PARAMS` | `<checkout>/../BindCraft2-d502f19a`, its `.venv/bin/python`, `<asset-root>/checkpoints/af2` |
| `TMPDIR` | `/tmp` |

Its first line marks it as managed by `trex setup`: a rerun of setup regenerates it,
and setup refuses to overwrite an `installation.env` without that line. Git
ignores it, so it does not make the checkout dirty for `trex prepare`. Copy it to
add keys, for example `TREX_CLAUDE_BINARY`; without `trex setup`,
start from
[installation.env.example](../examples/publication_campaign/installation.env.example).

See [installation profile](running.md#installation-profile) for the other
keys.

## Check the installation

`trex-validate` checks the target assets, the backend environments and the reviewed
runtime overlays for one target. It needs no GPU and makes no LLM call. Run it from
the checkout with the controller environment active:

```bash
set -a; source installation.env; set +a
trex-validate --target cd45 --asset-root /absolute/path/to/T-REX-assets/targets \
  --require-backends --verify-backend-revisions
```

It lists each check and ends with `Preflight passed.`; `--json` prints the same
report as JSON. `--verify-checkpoint-content` also rehashes the checkpoint files
(slower).

Then, from the checkout on a host that can read your CUDA 12 toolkit (often a GPU node),
check the default-pool plugins; it prints one `OK` line per plugin:

```bash
bash scripts/install_default_pool.sh --check
```
