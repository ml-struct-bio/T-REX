# PXDesign method plugin

This plugin adds the official PXDesign `pipeline --preset extended` as a T-REX generator,
registered as family `pxdesign` (`trex.backends` entry point
`pxdesign = trex_pxdesign.adapter:create_adapter`). It does not modify T-REX's canonical AF2
SU rule. The native AF2-IG and Protenix values are diagnostic evidence; T-REX evaluates the
selected complexes independently with canonical AF2.

## Install

Five steps: the adapter, the native environment, the weights, the runtime entry and a
check. Run the downloads and installs on a host with network access (a login node is
fine); put everything on a filesystem the GPU nodes can read. About 17 GB in total
(environment 6.7 GB, cuDNN 1 GB, AF2 and ProteinMPNN weights 5.3 GB, checkpoints and CCD
cache 3.5 GB).

### 1. Adapter

From the T-REX checkout, with the controller environment active and uv on `PATH`
([plugins](../../docs/plugins.md)):

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-pxdesign
```

For checks in a shell, such as `trex-backend list`, you can register it with
`TREX_BACKEND_PLUGINS=trex_pxdesign.adapter:create_adapter` instead (not both). Do not set this
variable in an installation profile: `trex prepare` sets it for the run and rejects a profile
that sets it.

### 2. Native environment

These commands follow the upstream `install.sh` of PXDesign at the pinned commit (Python 3.11,
PyTorch 2.3.1 CUDA 12.1 wheels, Protenix `v0.5.0+pxd`, JAX 0.4.29, NumPy 1.26.3, CUTLASS v3.5.1),
with five differences: PXDesignBench is a private checkout with the T-REX GPU-binding overlay,
ColabDesign is pinned (upstream installs its current `HEAD`), a few unpinned dependencies are
pinned to versions that still work with JAX 0.4.29 and NumPy 1.26.3, cuDNN 9.1 for JAX is
staged in its own directory instead of `conda install cudnn`, and a `libcurand.so` linker alias
is added. You need conda (or mamba/micromamba, as upstream supports), and a CUDA 12 toolkit with
`nvcc` that the GPU nodes can read, for example `/usr/local/cuda-12.6` or the `CUDA_HOME` of a
site `cudatoolkit/12.x` module (verified with 12.6).

```bash
PX=/absolute/path/to/pxdesign          # install root
TREX=/absolute/path/to/T-REX           # T-REX checkout (controller environment in .venv-serving)
mkdir -p "$PX"

# PXDesign at the pinned commit
git clone https://github.com/bytedance/PXDesign "$PX/PXDesign"
git -C "$PX/PXDesign" checkout f788441313c84c3074fe9596ac2433f96b15c763

# Python environment (upstream install.sh steps)
conda create -y -p "$PX/env" python=3.11
PY="$PX/env/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install --no-cache-dir torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
"$PY" -m pip install --no-cache-dir "git+https://github.com/bytedance/Protenix.git@v0.5.0+pxd"
"$PY" -m pip install --no-cache-dir einops natsort dm-tree posix_ipc \
  "transformers==4.51.3" "dm-haiku==0.0.13" "optax==0.2.5"
"$PY" -m pip install --no-cache-dir --no-deps \
  "git+https://github.com/sokrypton/ColabDesign.git@e31a56fe1d9b4de25c8697f3a28b75892941cc72"
"$PY" -m pip install --no-cache-dir "jax[cuda]==0.4.29" \
  -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
"$PY" -m pip install --no-cache-dir "numpy==1.26.3"
# Newer releases of these need NumPy 2 or JAX >= 0.7; ColabDesign needs immutabledict
"$PY" -m pip install --no-cache-dir "ml-dtypes==0.5.4" "chex==0.1.90" "deepspeed==0.15.4" "immutabledict==4.3.1"

# PXDesignBench v0.1.2 (commit f6d0d72) as a private checkout with the GPU-binding overlay
git clone --branch v0.1.2 https://github.com/bytedance/PXDesignBench "$PX/PXDesignBench"
(cd "$TREX" && .venv-serving/bin/python -m trex.runtime_overlays pxdesignbench_gpu "$PX/PXDesignBench")
"$PY" -m pip install --no-cache-dir --no-deps -e "$PX/PXDesignBench"
"$PY" -m pip install -e "$PX/PXDesign"
"$PY" -m pip install --no-cache-dir ninja      # already present through deepspeed
"$PY" -m pip check                              # expect: No broken requirements found.

# cuDNN 9.1 for JAX, the curand linker alias and CUTLASS v3.5.1
"$PY" -m pip install --no-cache-dir --no-deps --target "$PX/jax_cudnn" nvidia-cudnn-cu12==9.1.1.17
NV="$PX/env/lib/python3.11/site-packages/nvidia"
mkdir -p "$PX/cuda_link_lib"
ln -s "$NV/curand/lib/libcurand.so.10" "$PX/cuda_link_lib/libcurand.so"
git clone --depth 1 --branch v3.5.1 https://github.com/NVIDIA/cutlass.git "$PX/cutlass"
git -C "$PX/cutlass" rev-parse HEAD             # f7b19de32c5d1f3cedfc735c2849f12b537522ee
```

The overlay command prints `applied` (or `already_applied`). It refuses any checkout other
than base commit `f6d0d72496c23ca1374df5943754f3454ae8c549` or one with other changes. Do not
patch a shared PXDesignBench installation that other runs use. With the overlay, the AF2 and
ProteinMPNN child launchers resolve local CUDA indices through the inherited device mask
(worker mask `3` plus local index `0` stays on GPU `3`); out-of-range indices fail instead of
selecting another GPU, and preflight rejects the unpatched package. The installs take about
10 minutes.

### 3. Weights

T-REX does not redistribute weights; download them from upstream. The URLs below are the ones
the pinned PXDesign commit uses: `download_tool_weights.sh` (AF2, ProteinMPNN, CCD cache) and
`URL` in `pxdesign/utils/infer.py` (checkpoints that upstream otherwise downloads on its first
run). The PXDesign object-storage URLs carry no revision and upstream publishes no checksums for
them; step 4 records the SHA256 of every file.

```bash
W="$PX/tool_weights"     # af2/ and mpnn/
D="$PX/data"             # checkpoint/ and ccd/
mkdir -p "$W/af2" "$W/mpnn" "$D/checkpoint" "$D/ccd"
cd "$PX"

# AlphaFold2 parameters (all 15 params_model_*.npz plus LICENSE)
curl -fL --retry 5 --retry-all-errors -C - -o "$W/alphafold_params_2022-12-06.tar" https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
tar -xf "$W/alphafold_params_2022-12-06.tar" -C "$W/af2" && rm "$W/alphafold_params_2022-12-06.tar"

# ProteinMPNN weights; upstream copies these three folders from a fresh clone, whose HEAD is this commit
git clone https://github.com/dauparas/ProteinMPNN ProteinMPNN-8907e667
git -C ProteinMPNN-8907e667 checkout 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
cp -r ProteinMPNN-8907e667/{ca_model_weights,soluble_model_weights,vanilla_model_weights} "$W/mpnn/"

# PXDesign and Protenix v0.5.0 checkpoints
for name in pxdesign_v0.1.0 protenix_base_default_v0.5.0 protenix_mini_default_v0.5.0 protenix_mini_tmpl_v0.5.0; do
  curl -fL --retry 5 --retry-all-errors -C - -o "$D/checkpoint/$name.pt" "https://pxdesign.tos-cn-beijing.volces.com/release_model/$name.pt"
done

# CCD cache
for name in components.v20240608.cif components.v20240608.cif.rdkit_mol.pkl clusters-by-entity-40.txt; do
  curl -fL --retry 5 --retry-all-errors -C - -o "$D/ccd/$name" "https://pxdesign.tos-cn-beijing.volces.com/release_data/$name"
done

# Check the AF2 files against the SHA256 values T-REX records
jq -r '.files[] | "\(.sha256)  \(.path)"' "$TREX/config/reproducibility/af2_parameters_manifest.json" \
  | (cd "$W/af2" && sha256sum -c -)
sha256sum "$W/mpnn/vanilla_model_weights/v_48_020.pt"
# c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd
```

Use one checkpoint directory for all four `.pt` files: upstream startup looks for the three
Protenix checkpoints next to `pxdesign_v0.1.0.pt` and downloads any that are missing (GPU nodes
often have no network). It likewise needs the three CCD files in `ccd_dir`.

### 4. Runtime entry

The native runtime is an operator-owned JSON file with a `methods.pxdesign` entry; the runtime
registry's `methods_runtime` points to it ([plugins](../../docs/plugins.md)). PXDesign also
needs a homology-searched MSA for every distinct target chain sequence: a directory with
`non_pairing.a3m` and `pairing.a3m`, each starting with the exact target sequence. Upstream's
`pxdesign prepare-msa` submits to the PXDesign MSA server, which as of December 2026 accepts
no new submissions; the command then writes a query-only MSA without failing, which preflight
rejects in `searched` mode. Use any search that writes an A3M whose first record is the target
sequence (ColabFold MMseqs2 server, HHblits, jackhmmer). The example below uses the public
ColabFold server for the CD45 example target. For a single-chain target `pairing.a3m` holds
only the query, as T-REX itself writes when a campaign gives no paired alignment.

```bash
MSA="$PX/msa/cd45"
mkdir -p "$MSA" && cd "$MSA"
cp /absolute/path/to/T-REX-assets/targets/bindcraft_targets/CD45.pdb .
# The exact chain sequence T-REX reads from the structure
SEQ=$(cd "$TREX" && .venv-serving/bin/python -c \
  'import sys; from trex.methods.contracts import target_identity; print(target_identity(sys.argv[1], ["A"])["sequence"])' \
  "$MSA/CD45.pdb")
# Search UniRef on the ColabFold MMseqs2 server
ID=$(curl -fsS -X POST https://api.colabfold.com/ticket/msa --data-urlencode "q=>query
$SEQ" -d mode=env | jq -r .id)
until [ "$(curl -fsS "https://api.colabfold.com/ticket/$ID" | jq -r .status)" = COMPLETE ]; do sleep 10; done
curl -fsS -o colabfold.tar.gz "https://api.colabfold.com/result/download/$ID"
tar -xzf colabfold.tar.gz uniref.a3m
tr -d '\000' < uniref.a3m > non_pairing.a3m          # drop the trailing NUL byte
printf '>query\n%s\n' "$SEQ" > pairing.a3m
rm colabfold.tar.gz uniref.a3m CD45.pdb             # keep only the two alignments: all files here are hashed
grep -c '^>' non_pairing.a3m                        # more than 1 (101 for CD45)
```

The ColabFold server is a shared, rate-limited service; send one search at a time. To use
your own alignment instead, skip the search lines and save it as `$MSA/non_pairing.a3m`
(first record = the exact target sequence) next to the query-only `pairing.a3m`.

If the status shows `ERROR`, stop the loop and resubmit later.

Then write the entry and add the SHA256 of every file that preflight checks: every file under
the checkpoint, CCD, AF2, ProteinMPNN and MSA directories, every file directly in
`jax_cudnn_dir`, and six installed PXDesignBench source files. Asset keys are resolved
absolute paths.

```bash
RUNTIME="$PX/methods_runtime.json"
CUDA_HOME=/usr/local/cuda-12.6                 # your CUDA 12 toolkit
CUDNN="$PX/jax_cudnn/nvidia/cudnn/lib"
jq -n --arg px "$PX" --arg w "$W" --arg d "$D" --arg cuda "$CUDA_HOME" --arg cudnn "$CUDNN" \
      --arg seq "$SEQ" --arg key "$(printf %s "$SEQ" | sha256sum | cut -d' ' -f1)" --arg msa "$MSA" '
  {methods: {pxdesign: {
    repo: "\($px)/PXDesign", python: "\($px)/env/bin/python",
    checkpoint_dir: "\($d)/checkpoint", protenix_checkpoint_dir: "\($d)/checkpoint",
    ccd_dir: "\($d)/ccd", tool_weights_root: $w,
    af2_params_dir: "\($w)/af2", mpnn_weights_dir: "\($w)/mpnn",
    jax_cudnn_dir: $cudnn, cuda_home: $cuda,
    nvidia_package_root: "\($px)/env/lib/python3.11/site-packages/nvidia",
    cuda_link_lib: "\($px)/cuda_link_lib", cutlass_path: "\($px)/cutlass",
    target_msas: {($key): {sequence: $seq, msa_dir: $msa, msa_mode: "searched"}},
    assets: {}}}}' > "$RUNTIME"

BENCH="$PX/PXDesignBench/pxdbench"
{ find "$D/checkpoint" "$D/ccd" "$W/af2" "$W/mpnn" "$MSA" -type f
  find "$CUDNN" -maxdepth 1 -type f
  printf "$BENCH/%s\n" globals.py pxd_configs/eval.py tools/base.py tools/ptx/ptx.py \
    tools/af2/af2_predictor.py tools/protmpnn/vanilla_mpnn_predictor.py
} | xargs -d '\n' realpath | sort -u | xargs -d '\n' sha256sum \
  | jq -Rn '[inputs | capture("^(?<h>[0-9a-f]{64})  (?<p>.+)$") | {(.p): .h}] | add' > "$PX/assets.json"
jq --slurpfile a "$PX/assets.json" '.methods.pxdesign.assets = $a[0]' "$RUNTIME" > "$RUNTIME.tmp" \
  && mv "$RUNTIME.tmp" "$RUNTIME"
jq '.methods.pxdesign.assets | length' "$RUNTIME"    # 52 with this layout
```

Rebuild the assets map whenever a hashed file changes. Do not add files to these directories
afterwards (for example by running upstream PXDesign directly with them): preflight rejects any
file that is not in `assets`.

The entry's fields:

- `repo`: clean PXDesign checkout at the pinned commit; `python`: its interpreter, which must
  import the overlaid PXDesignBench checkout (installed version `0.1.2`).
- `target_msas`: SHA256(sequence) → `{sequence, msa_dir, msa_mode}`. Every distinct physical
  target sequence must be present, and the query of `pairing.a3m` and `non_pairing.a3m` in
  `msa_dir` must equal it exactly. `msa_mode` is `searched` (the MSA must contain homologs) or
  `query_only_fallback` (only the query). Root-level `target_sequence`/`msa_dir`/`msa_mode`
  keys are rejected. Do not duplicate a single file as a synthetic paired MSA.
- `checkpoint_dir` (`pxdesign_v0.1.0.pt`) and `protenix_checkpoint_dir`
  (`protenix_{base_default,mini_default,mini_tmpl}_v0.5.0.pt`; upstream startup checks all
  three, even though extended evaluation uses the base model).
- `tool_weights_root`, with `af2_params_dir` exactly `<tool_weights_root>/af2`
  (`params_model_1.npz` and `params_model_{1..5}_ptm.npz` required) and `mpnn_weights_dir`
  exactly `<tool_weights_root>/mpnn` (`vanilla_model_weights/v_48_020.pt` required).
- `ccd_dir`: the CCD cache (`PROTENIX_DATA_ROOT_DIR`).
- `jax_cudnn_dir`: cuDNN 9.1 (`libcudnn.so.9`) for JAX; Torch keeps its own cuDNN 8.
- `cuda_home` (`bin/nvcc`), `nvidia_package_root` (cuBLAS, cuSOLVER, cuDNN, cuRAND, cuSPARSE
  and cuFFT headers), `cuda_link_lib` (`libcurand.so` →
  `<nvidia_package_root>/curand/lib/libcurand.so.10`) and `cutlass_path` (commit
  `f7b19de32c5d1f3cedfc735c2849f12b537522ee`) are checked, not hashed. The environment must
  provide `bin/ninja`; the plugin adds it and the CUDA `bin` to the worker `PATH`.
- `gpu_qualification`: only with `trex prepare --certify`, a GPU receipt bound to this plugin
  and host revision.

**Other targets.** Repeat the MSA commands for each target and add its record to
`target_msas` (and its files to `assets`), or give the alignments in the campaign:
`target.msa.<chain>` takes `unpaired`, optional `paired` and optional `pxdesign_unpaired` A3M
paths, and `pxdesign_msa_mode: query_only_fallback` for a query-only chain (omitted means
`searched`). An absent paired alignment is represented by its query, never by fabricated
homolog pairing. If the campaign sets `target.msa`, prepare replaces `target_msas` with
records built from those alignments in a run-local copy of the runtime file; the operator file
still needs one valid record for `trex-backend validate`
([target MSAs](../../docs/new_target.md#target-msas-pxdesign-and-optional-predictors)).
Without `target.msa`, prepare fails if the runtime's `target_msas` do not match the
campaign target.

Keep `TMPDIR` at most 73 characters in the installation profile: PXDesign imports Protenix,
which makes a longer `TMPDIR` hang the worker, so `trex prepare` refuses longer values
([installation profile](../../docs/running.md#installation-profile)).

### 5. Check

From the T-REX checkout with the controller environment active (CPU only; under a minute,
most of it hashing the weights):

```bash
TREX_METHODS_RUNTIME="$RUNTIME" TREX_DISABLE_ENTRYPOINT_BACKENDS=1 \
TREX_BACKEND_PLUGINS=trex_pxdesign.adapter:create_adapter trex-backend validate
```

Expected output:

```text
OK	pxdesign	Pinned source and checkpoint hashes verified; certification not requested
Validated 1 backend extension(s).
```

A `FAIL` line names the first failed check. To enable PXDesign in a campaign, add its
execution contract from
[plugin_contracts.json](../../examples/publication_campaign/plugin_contracts.json) and this
runtime file to the runtime registry, as in
[runtime registry for the plugins](../../examples/publication_campaign/README.md#runtime-registry-for-the-plugins).

## Scientific choices

- PXDesign source: [bytedance/PXDesign](https://github.com/bytedance/PXDesign) commit
  `f788441313c84c3074fe9596ac2433f96b15c763`.
- PXDesignBench: official `v0.1.2` (the installed package version is checked, and its
  critical Python files must be pinned in the runtime asset manifest).
- Full input target chains; no crop. One to three physical target chains, including
  heteromers, each with a sequence-matched MSA. Identical sequences reuse the same alignment.
  Hotspots use PDB author chain/residue numbers and are checked against the exact sequence
  map. Forbidden surfaces are not supported.
- `num_samples` is the number of raw diffusion samples: 1–500, default 500 (the official
  extended default). `return_topk` (1, 2, 3, 4, 5, 8, 10 or 16; default 5) is the number of
  ranked outputs sent to canonical AF2, capped at the raw sample count; both bound the
  launch's evaluation reservation. The full upstream ranking stays in the hashed native summary.
- Diffusion `nsteps` is 200/400/600 (default 400); 200 and 600 are exploratory choices, not
  proven improvements. BF16, fast layer normalization, DeepSpeed Evo attention, AF2-IG and
  Protenix extended evaluation remain unchanged.
- One exact length per launch (native range 10–250; see [plugins](../../docs/plugins.md)),
  recorded in `pxdesign_input_metadata.json`.
- Ranked output chain IDs are decoded by full target sequence, never by assuming A or B. An
  invalid or partial target, binder length or metric is rejected with a reason in
  `rejected_outputs.json`.

## Outputs

Each launch writes `pxdesign_input.yaml`, `pxdesign_input_metadata.json`,
`native_pipeline.log` and the native tree under `native/` (ranked table
`native/design_outputs/trex_design/summary.csv`). Each ranked output within `return_topk`
yields `complex_<i>.pdb`, `assessment_<i>.json` and `completed_<iiii>.json`.

Native metrics are prefixed `pxdesign_`: `af2_iptm`, `af2_ipAE`, `af2_plddt`,
`af2_complex_pred_design_rmsd`, `ptx_iptm`, `ptx_iptm_binder`, `ptx_plddt`, `ptx_ptm_binder`,
plus launch-level `upstream_ranked_count`, `return_topk`, `upstream_pass_count` and
`upstream_pass_count_beyond_topk` (pass counts only when the summary has upstream success
columns). `ptx_iptm` is whole-complex confidence, including target-target interfaces;
`ptx_iptm_binder` is the pinned Protenix binder chain score (mean of its chain-pair ipTMs).
Their values can differ markedly for multichain targets. None of these is canonical SU or a
binding affinity. Native ranking and filters are unchanged.

Upstream recommends 10000+ designs over many launches for production use.

## Licences

AlphaFold2 parameters CC BY 4.0 (DeepMind); ProteinMPNN MIT; PXDesign is Apache 2.0 and
Protenix states Apache 2.0 for its code and model parameters. Check the upstream licences of
PXDesign, PXDesignBench, Protenix, ColabDesign, CUTLASS, cuDNN and the model weights before use.
