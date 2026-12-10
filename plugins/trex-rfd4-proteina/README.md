# trex-rfd4-proteina

T-REX generator plugin for [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina),
registered as the family `rfd4_proteina`, part of the default method pool. RFD4-Proteina
co-designs binder sequence and structure; its native outputs carry geometry diagnostics
only, and every design goes to canonical AF2 (`structure_refilter`) for SU. Pinned
upstream: tag `v0.0.3`, commit `bc004fe61811225b83ef5a815963dfed47dd3639`.

## Setup

`scripts/install_default_pool.sh` (README installation step 3) already ran these steps; skip to [Check](#check).

Run from the T-REX checkout with the controller environment active
(`source .venv-serving/bin/activate`), on a host with internet access (no GPU needed).
About 10 GB of disk. `RFD4_HOME` is any folder the compute nodes can read.

```bash
export RFD4_HOME="$(cd .. && pwd)/rfd4-proteina"   # any folder the compute nodes can read; change if you like
mkdir -p "$RFD4_HOME"

# 1. Adapter, in the T-REX controller environment
uv pip install --python "$(command -v python)" -e plugins/trex-rfd4-proteina

# 2. RFD4-Proteina at the pinned commit, with upstream's setup script (CUDA 13)
cd "$RFD4_HOME"
git clone https://github.com/RosettaCommons/RFD4-Proteina RFD4-Proteina-bc004fe6
git -C RFD4-Proteina-bc004fe6 checkout bc004fe61811225b83ef5a815963dfed47dd3639
(cd RFD4-Proteina-bc004fe6 && bash setup.sh --skip-weights --skip-search-envs)

# 3. Weights at the revision upstream pins
REV=a06e2509c7033b010fc43614e9fd840303588502
mkdir -p "$RFD4_HOME/weights-a06e2509"
for f in config.json model.safetensors; do
  curl -fL -o "$RFD4_HOME/weights-a06e2509/$f" \
    "https://huggingface.co/nvidia/RFD4-Proteina/resolve/$REV/$f"
done

# 4. Runtime entry: $RFD4_HOME/methods_runtime.rfd4_proteina.json
mkdir -p compile-cache
jq -n --arg home "$RFD4_HOME" \
  --argjson assets "$(sha256sum "$RFD4_HOME"/weights-a06e2509/{config.json,model.safetensors} \
                      | jq -Rn '[inputs | split("  ") | {(.[1]): .[0]}] | add')" \
  '{methods: {rfd4_proteina: {
      repo: "\($home)/RFD4-Proteina-bc004fe6",
      python: "\($home)/RFD4-Proteina-bc004fe6/.venv/bin/python",
      model_bundle: "\($home)/weights-a06e2509",
      hf_revision: "a06e2509c7033b010fc43614e9fd840303588502",
      compile_cache_blob: "\($home)/compile-cache/rfd4",
      assets: $assets}}}' > methods_runtime.rfd4_proteina.json
cd -
```

For GPU nodes with a CUDA 12 driver, the runtime entry fields and an RFD4-only campaign:
[details](DETAILS.md).

## Check

From the T-REX checkout with the controller environment active (no GPU needed):

```bash
TREX_METHODS_RUNTIME="$RFD4_HOME/methods_runtime.rfd4_proteina.json" \
TREX_DISABLE_ENTRYPOINT_BACKENDS=1 \
TREX_BACKEND_PLUGINS=trex_rfd4_proteina.adapter:create_adapter trex-backend validate
```

Expected output:

```text
OK	rfd4_proteina	Pinned source and checkpoint hashes verified; certification not requested
Validated 1 backend extension(s).
```

## Action parameters

| Parameter | Values (default) |
|---|---|
| `num_samples` | 1–64 designs (8) |
| `recycle_preset` | `medium`, `low`, `high` (`medium`; `low`/`high` are exploratory) |
| `backbone_tsr_k` | 1, 8, 16, 32 (16) |
| `latent_tsr_k` | 1, 2, 4, 8 (4) |
| `nsteps` | 40, 60, 80 (60) |
| `recycle_shape` | `front_loaded`, `flat` (`front_loaded`) |

More: [details](DETAILS.md) (pins, recipe, inputs, outputs, tests). See the upstream
licence of RFD4-Proteina and of its model weights.
