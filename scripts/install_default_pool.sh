#!/usr/bin/env bash
# Install the default-pool plugins (BindCraft2, RFD4-Proteina, PXDesign) next to the
# T-REX checkout, with the commands of their guides, and write the combined runtime file.
#
#   bash scripts/install_default_pool.sh --cuda-home <CUDA 12 toolkit>   # host with internet
#   bash scripts/install_default_pool.sh --check                         # host that can read it
#
# Run from the T-REX checkout after `trex setup`. Needs conda, jq and uv. Layout, next to
# the checkout: BindCraft2-d502f19a/, rfd4-proteina/, pxdesign/ and methods_runtime.json.
# The guides in plugins/trex-{bindcraft2,rfd4-proteina,pxdesign}/README.md describe each step.
set -euo pipefail

TREX="$PWD"
ROOT="$(cd .. && pwd)"
ASSETS="${ASSETS:-$ROOT/T-REX-assets}"
BC2="$ROOT/BindCraft2-d502f19a"
RFD4_HOME="$ROOT/rfd4-proteina"
PX="$ROOT/pxdesign"
RUNTIME="$ROOT/methods_runtime.json"
SERVING="$TREX/.venv-serving/bin"
[ -x "$SERVING/python" ] || { echo "Run from the T-REX checkout after trex setup" >&2; exit 2; }

if [ "${1:-}" = --check ]; then
  export TREX_DISABLE_ENTRYPOINT_BACKENDS=1
  set -a; . "$TREX/installation.env"; set +a   # the BindCraft2 paths written below
  TREX_BACKEND_PLUGINS=trex_bindcraft2.adapter:create_adapter "$SERVING/trex-backend" validate
  for plugin in rfd4_proteina pxdesign; do
    TREX_METHODS_RUNTIME="$RUNTIME" TREX_BACKEND_PLUGINS="trex_$plugin.adapter:create_adapter" \
      "$SERVING/trex-backend" validate
  done
  exit 0
fi
[ "${1:-}" = --cuda-home ] && [ -x "${2:-}/bin/nvcc" ] \
  || { echo "Usage: $0 --cuda-home <CUDA 12 toolkit with bin/nvcc> | --check" >&2; exit 2; }
CUDA_HOME="$2"
command -v conda >/dev/null || { echo "conda is required for PXDesign" >&2; exit 2; }
clone() { [ -d "$2" ] || git clone "$1" "$2"; git -C "$2" checkout -q "$3"; }
# Download once: an existing file is kept; a new one is completed as DEST.part, then renamed.
fetch() { [ -s "$2" ] || { curl -fL --retry 5 --retry-all-errors -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }; }

# Adapters, in the T-REX controller environment
for plugin in bindcraft2 rfd4-proteina pxdesign; do
  uv pip install --python "$SERVING/python" -e "plugins/trex-$plugin"
done

# BindCraft2 (plugins/trex-bindcraft2/README.md), with no Python or Conda environment active
(
  PATH="$(printf %s "$PATH" | tr : '\n' | grep -vxF -e "$SERVING" -e "${CONDA_PREFIX:-/nonexistent}/bin" | paste -sd:)"
  unset VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV
  clone https://github.com/PacesaLab/BindCraft2.git "$BC2" d502f19a187a1bc8c05e833ca9cbab7bc1934fe7
  cd "$BC2"
  [ -d .venv ] || uv venv --seed --python 3.12 .venv
  BINDCRAFT_AF2_PARAMS="$ASSETS/checkpoints/af2" bash install.sh --no-weights
)

# RFD4-Proteina (plugins/trex-rfd4-proteina/README.md)
mkdir -p "$RFD4_HOME/compile-cache" "$RFD4_HOME/weights-a06e2509"
clone https://github.com/RosettaCommons/RFD4-Proteina "$RFD4_HOME/RFD4-Proteina-bc004fe6" \
  bc004fe61811225b83ef5a815963dfed47dd3639
(cd "$RFD4_HOME/RFD4-Proteina-bc004fe6" && bash setup.sh --skip-weights --skip-search-envs)
REV=a06e2509c7033b010fc43614e9fd840303588502
for f in config.json model.safetensors; do
  fetch "https://huggingface.co/nvidia/RFD4-Proteina/resolve/$REV/$f" "$RFD4_HOME/weights-a06e2509/$f"
done
jq -n --arg home "$RFD4_HOME" --arg rev "$REV" \
  --argjson assets "$(sha256sum "$RFD4_HOME"/weights-a06e2509/{config.json,model.safetensors} \
                      | jq -Rn '[inputs | split("  ") | {(.[1]): .[0]}] | add')" \
  '{methods: {rfd4_proteina: {
      repo: "\($home)/RFD4-Proteina-bc004fe6",
      python: "\($home)/RFD4-Proteina-bc004fe6/.venv/bin/python",
      model_bundle: "\($home)/weights-a06e2509", hf_revision: $rev,
      compile_cache_blob: "\($home)/compile-cache/rfd4", assets: $assets}}}' \
  > "$RFD4_HOME/methods_runtime.rfd4_proteina.json"

# PXDesign (plugins/trex-pxdesign/README.md): native environment
mkdir -p "$PX"
clone https://github.com/bytedance/PXDesign "$PX/PXDesign" f788441313c84c3074fe9596ac2433f96b15c763
[ -x "$PX/env/bin/python" ] || conda create -y -p "$PX/env" python=3.11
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
"$PY" -m pip install --no-cache-dir "ml-dtypes==0.5.4" "chex==0.1.90" "deepspeed==0.15.4" "immutabledict==4.3.1"
[ -d "$PX/PXDesignBench" ] || {
  git clone --branch v0.1.2 https://github.com/bytedance/PXDesignBench "$PX/PXDesignBench"
  "$SERVING/python" -m trex.runtime_overlays pxdesignbench_gpu "$PX/PXDesignBench"
}
"$PY" -m pip install --no-cache-dir --no-deps -e "$PX/PXDesignBench"
"$PY" -m pip install -e "$PX/PXDesign"
"$PY" -m pip install --no-cache-dir ninja
"$PY" -m pip check
"$PY" -m pip install --no-cache-dir --no-deps --target "$PX/jax_cudnn" nvidia-cudnn-cu12==9.1.1.17
mkdir -p "$PX/cuda_link_lib"
ln -sfn "$PX/env/lib/python3.11/site-packages/nvidia/curand/lib/libcurand.so.10" "$PX/cuda_link_lib/libcurand.so"
[ -d "$PX/cutlass" ] || git clone --depth 1 --branch v3.5.1 https://github.com/NVIDIA/cutlass.git "$PX/cutlass"

# PXDesign weights
W="$PX/tool_weights"; D="$PX/data"
mkdir -p "$W/af2" "$W/mpnn" "$D/checkpoint" "$D/ccd"
AF2_MANIFEST="$TREX/config/reproducibility/af2_parameters_manifest.json"
af2_ok() { jq -r '.files[] | "\(.sha256)  \(.path)"' "$AF2_MANIFEST" | (cd "$W/af2" && sha256sum -c --quiet -); }
if ! af2_ok >/dev/null 2>&1; then
  if [ -f "$ASSETS/checkpoints/af2/LICENSE" ]; then
    # The same files as T-REX-assets/checkpoints/af2 (one manifest): hard-link, else copy
    jq -r '.files[].path' "$AF2_MANIFEST" | while read -r f; do
      ln -fL "$ASSETS/checkpoints/af2/$f" "$W/af2/$f" 2>/dev/null || cp -fL "$ASSETS/checkpoints/af2/$f" "$W/af2/$f"
    done
  else
    fetch https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar "$W/alphafold_params_2022-12-06.tar"
    tar -xf "$W/alphafold_params_2022-12-06.tar" -C "$W/af2" && rm "$W/alphafold_params_2022-12-06.tar"
  fi
fi
clone https://github.com/dauparas/ProteinMPNN "$PX/ProteinMPNN-8907e667" 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
cp -r "$PX"/ProteinMPNN-8907e667/{ca_model_weights,soluble_model_weights,vanilla_model_weights} "$W/mpnn/"
for name in pxdesign_v0.1.0 protenix_base_default_v0.5.0 protenix_mini_default_v0.5.0 protenix_mini_tmpl_v0.5.0; do
  fetch "https://pxdesign.tos-cn-beijing.volces.com/release_model/$name.pt" "$D/checkpoint/$name.pt"
done
for name in components.v20240608.cif components.v20240608.cif.rdkit_mol.pkl clusters-by-entity-40.txt; do
  fetch "https://pxdesign.tos-cn-beijing.volces.com/release_data/$name" "$D/ccd/$name"
done
af2_ok

# PXDesign: CD45 MSA from the public ColabFold server, and the runtime entry
MSA="$PX/msa/cd45"
mkdir -p "$MSA"
SEQ=$("$SERVING/python" -c \
  'import sys; from trex.methods.contracts import target_identity; print(target_identity(sys.argv[1], ["A"])["sequence"])' \
  "$ASSETS/targets/bindcraft_targets/CD45.pdb")
if [ ! -s "$MSA/non_pairing.a3m" ]; then
  ID=$(curl -fsS -X POST https://api.colabfold.com/ticket/msa --data-urlencode "q=>query
$SEQ" -d mode=env | jq -r .id)
  until [ "$(curl -fsS "https://api.colabfold.com/ticket/$ID" | jq -r .status)" = COMPLETE ]; do sleep 10; done
  curl -fsS "https://api.colabfold.com/result/download/$ID" | tar -xzO uniref.a3m | tr -d '\000' > "$MSA/non_pairing.a3m"
fi
printf '>query\n%s\n' "$SEQ" > "$MSA/pairing.a3m"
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
    assets: {}}}}' > "$PX/methods_runtime.json"
BENCH="$PX/PXDesignBench/pxdbench"
{ find "$D/checkpoint" "$D/ccd" "$W/af2" "$W/mpnn" "$MSA" -type f
  find "$CUDNN" -maxdepth 1 -type f
  printf "$BENCH/%s\n" globals.py pxd_configs/eval.py tools/base.py tools/ptx/ptx.py \
    tools/af2/af2_predictor.py tools/protmpnn/vanilla_mpnn_predictor.py
} | xargs -d '\n' realpath | sort -u | xargs -d '\n' sha256sum \
  | jq -Rn '[inputs | capture("^(?<h>[0-9a-f]{64})  (?<p>.+)$") | {(.p): .h}] | add' > "$PX/assets.json"
jq --slurpfile a "$PX/assets.json" '.methods.pxdesign.assets = $a[0]' "$PX/methods_runtime.json" \
  > "$PX/methods_runtime.json.tmp" && mv "$PX/methods_runtime.json.tmp" "$PX/methods_runtime.json"

# Combined runtime file for the Quick Start
jq -s '{methods: (map(.methods) | add)}' \
  "$RFD4_HOME/methods_runtime.rfd4_proteina.json" "$PX/methods_runtime.json" > "$RUNTIME"
# Installation-profile keys for BindCraft2 and a short TMPDIR (PXDesign: at most 73
# characters). `trex setup` regenerates installation.env; rerun this script after it.
grep -q '^TREX_BINDCRAFT2_REPO=' "$TREX/installation.env" || cat >> "$TREX/installation.env" <<EOF
TMPDIR=/tmp
TREX_BINDCRAFT2_REPO=$BC2
TREX_BINDCRAFT2_PYTHON=$BC2/.venv/bin/python
TREX_BINDCRAFT2_AF2_PARAMS=$ASSETS/checkpoints/af2
EOF
echo "Installed. Runtime file: $RUNTIME; BindCraft2 paths and TMPDIR: $TREX/installation.env"
echo "Next, on a host that can read $CUDA_HOME: bash scripts/install_default_pool.sh --check"
