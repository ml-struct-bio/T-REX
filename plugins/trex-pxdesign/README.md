# trex-pxdesign

T-REX generator plugin for [PXDesign](https://github.com/bytedance/PXDesign) (the official
`pipeline --preset extended`), registered as the family `pxdesign`, part of the default
method pool. The native AF2-IG and Protenix values are diagnostic only; T-REX evaluates the
selected complexes independently with canonical AF2 for SU. Pinned upstream: commit
`f788441313c84c3074fe9596ac2433f96b15c763`.

## Setup

`scripts/install_default_pool.sh` (README installation step 3) already ran these steps; skip to [Check](#check).

Run from the T-REX checkout with the controller environment active
(`source .venv-serving/bin/activate`), on a host with internet access (no GPU needed). You
need conda (or mamba/micromamba) and a CUDA 12 toolkit with `nvcc` that the GPU nodes can
read. About 17 GB of disk, on a filesystem the GPU nodes can read.

```bash
# 1. Adapter, in the T-REX controller environment
uv pip install --python "$(command -v python)" -e plugins/trex-pxdesign

# 2. Native environment (upstream install.sh with pinned versions; about 10 minutes)
PX="$(cd .. && pwd)/pxdesign"          # install root; any folder the compute nodes can read
TREX="$PWD"                            # T-REX checkout (controller environment in .venv-serving)
mkdir -p "$PX"

git clone https://github.com/bytedance/PXDesign "$PX/PXDesign"
git -C "$PX/PXDesign" checkout f788441313c84c3074fe9596ac2433f96b15c763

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

# 3. Weights (the URLs the pinned PXDesign commit uses)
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

**4. Target MSA and runtime entry.** PXDesign needs a homology-searched MSA of the target.
This searches the CD45 example target on the public ColabFold server (shared and
rate-limited: one search at a time). To use your own alignment instead, skip the search
lines and save it as `$MSA/non_pairing.a3m` (first record = the exact target sequence) next
to the query-only `pairing.a3m`.

```bash
MSA="$PX/msa/cd45"
mkdir -p "$MSA" && cd "$MSA"
cp "$TREX/../T-REX-assets/targets/bindcraft_targets/CD45.pdb" .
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

# Runtime entry $PX/methods_runtime.json, with the SHA256 of every file preflight checks
PX_RUNTIME="$PX/methods_runtime.json"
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
    assets: {}}}}' > "$PX_RUNTIME"

BENCH="$PX/PXDesignBench/pxdbench"
{ find "$D/checkpoint" "$D/ccd" "$W/af2" "$W/mpnn" "$MSA" -type f
  find "$CUDNN" -maxdepth 1 -type f
  printf "$BENCH/%s\n" globals.py pxd_configs/eval.py tools/base.py tools/ptx/ptx.py \
    tools/af2/af2_predictor.py tools/protmpnn/vanilla_mpnn_predictor.py
} | xargs -d '\n' realpath | sort -u | xargs -d '\n' sha256sum \
  | jq -Rn '[inputs | capture("^(?<h>[0-9a-f]{64})  (?<p>.+)$") | {(.p): .h}] | add' > "$PX/assets.json"
jq --slurpfile a "$PX/assets.json" '.methods.pxdesign.assets = $a[0]' "$PX_RUNTIME" > "$PX_RUNTIME.tmp" \
  && mv "$PX_RUNTIME.tmp" "$PX_RUNTIME"
jq '.methods.pxdesign.assets | length' "$PX_RUNTIME"    # 52 with this layout
cd "$TREX"
```

Do not add files to these directories afterwards: preflight rejects any file that is not in
`assets`. Other targets, the entry's fields and installation notes: [details](DETAILS.md).

## Check

From the T-REX checkout with the controller environment active, on a host that can read
the entry's `cuda_home` (`bin/nvcc`; on some clusters only GPU nodes can):

```bash
TREX_METHODS_RUNTIME="$PX_RUNTIME" TREX_DISABLE_ENTRYPOINT_BACKENDS=1 \
TREX_BACKEND_PLUGINS=trex_pxdesign.adapter:create_adapter trex-backend validate
```

Expected output:

```text
OK	pxdesign	Pinned source and checkpoint hashes verified; certification not requested
Validated 1 backend extension(s).
```

A `FAIL` line names the first failed check. The first import on a compute node can take a few
minutes while its files are read from shared storage (longer on a CPU-only node, where
DeepSpeed falls back to CPU); the check allows up to 300 s.

## Action parameters

| Parameter | Values (default) |
|---|---|
| `num_samples` | 1–500 raw diffusion samples (500, the official extended default) |
| `return_topk` | 1, 2, 3, 4, 5, 8, 10 or 16 ranked outputs sent to canonical AF2 (5) |
| `nsteps` | 200, 400, 600 diffusion steps (400; 200 and 600 are exploratory) |
| `binder_length` | 10–250, one exact length per launch |

More: [details](DETAILS.md) (scientific choices, outputs, licences). AlphaFold2 parameters
are CC BY 4.0 (DeepMind); PXDesign and Protenix are Apache 2.0; check the upstream licences
before use.
