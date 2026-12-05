# trex-rfd4-proteina

T-REX generator plugin for [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina),
registered as family `rfd4_proteina` (`trex.backends` entry point
`rfd4_proteina = trex_rfd4_proteina.adapter:create_adapter`). RFD4-Proteina co-designs
binder sequence and structure; native outputs carry geometry diagnostics only, and
every design goes to canonical AF2 (`structure_refilter`) for SU.

## Install

Five steps. Steps 2 and 3 download packages and weights, so run them on a machine with
internet access (on a cluster, the login node, as for `trex setup`). They need Linux
x86_64, `git`, `curl`, `jq` and [uv](https://docs.astral.sh/uv/), and about 10 GB of disk
(environment 7.5 GB, weights 1.7 GB; the uv download cache adds about 8 GB until cleaned).

Pick one folder for the RFD4-Proteina files; the commands below use it:

```bash
export RFD4_HOME=/path/to/rfd4-proteina      # any persistent folder
mkdir -p "$RFD4_HOME"
```

### 1. Adapter

In the T-REX checkout, with the controller environment active
(`source .venv-serving/bin/activate`):

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-rfd4-proteina
```

This registers the family `rfd4_proteina`; running it needs steps 2 to 4.

### 2. Native environment

Upstream source at tag `v0.0.3` and its own setup script (CUDA 13 route; it creates
`.venv` inside the checkout):

```bash
cd "$RFD4_HOME"
git clone https://github.com/RosettaCommons/RFD4-Proteina RFD4-Proteina-bc004fe6
git -C RFD4-Proteina-bc004fe6 checkout bc004fe61811225b83ef5a815963dfed47dd3639
(cd RFD4-Proteina-bc004fe6 && bash setup.sh --skip-weights --skip-search-envs)
```

For a CUDA 12 driver, follow the manual install in upstream `docs/installation.rst`
with `uv pip install --no-sources --torch-backend cu126 -e '.[all-cuda12]'`.

Do not edit tracked files in the checkout: T-REX refuses a checkout whose `HEAD` is
not `bc004fe6…` or whose tracked files are modified. The interpreter
`RFD4-Proteina-bc004fe6/.venv/bin/python` must import `rfproteina` from the checkout's
`src/` together with `torch`, `cuequivariance_torch`, `atomworks` and `Bio`, and have the
`rfd4-generate` script next to it; `setup.sh` provides all of this.

### 3. Weights

The model bundle (`config.json` + `model.safetensors`) at the Hugging Face revision that
upstream pins (`configs/inference.yaml`, `hf_ckpt_revision`); T-REX runs it offline:

```bash
REV=a06e2509c7033b010fc43614e9fd840303588502
mkdir -p "$RFD4_HOME/weights-a06e2509"
for f in config.json model.safetensors; do
  curl -fL -o "$RFD4_HOME/weights-a06e2509/$f" \
    "https://huggingface.co/nvidia/RFD4-Proteina/resolve/$REV/$f"
done
```

### 4. Runtime entry

T-REX finds the native install through a JSON file of runtime entries, one per plugin
(`{"methods": {"<family>": {...}}}`). The RFD4-Proteina entry:

```json
{
  "methods": {
    "rfd4_proteina": {
      "repo": "<RFD4_HOME>/RFD4-Proteina-bc004fe6",
      "python": "<RFD4_HOME>/RFD4-Proteina-bc004fe6/.venv/bin/python",
      "model_bundle": "<RFD4_HOME>/weights-a06e2509",
      "hf_revision": "a06e2509c7033b010fc43614e9fd840303588502",
      "compile_cache_blob": "<RFD4_HOME>/compile-cache/rfd4",
      "assets": {
        "<RFD4_HOME>/weights-a06e2509/config.json": "<sha256>",
        "<RFD4_HOME>/weights-a06e2509/model.safetensors": "<sha256>"
      }
    }
  }
}
```

| Field | Meaning |
|---|---|
| `repo` | The checkout from step 2 |
| `python` | Its `.venv/bin/python` (not a resolved symlink: `rfd4-generate` is looked up next to it) |
| `model_bundle` | The folder from step 3 |
| `hf_revision` | The 40-character weight revision of the bundle |
| `compile_cache_blob` | Base path of upstream's persistent `torch.compile` cache. Nothing to create beforehand: upstream writes `<dir>/<user>/<name>.inference.<torch version>` after the first launch and reuses it later, which saves the compile time of shapes already seen. Use a persistent, writable folder |
| `assets` | Absolute path → SHA256 of both bundle files; T-REX verifies them before each launch |

All paths are absolute and must be visible from the GPU nodes.

Write it with the paths and hashes filled in:

```bash
cd "$RFD4_HOME"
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
```

To combine it with the entries of other plugins into one file:
`jq -s '{methods: (map(.methods) | add)}' methods_runtime.*.json > methods_runtime.json`.

A campaign reads this file through its runtime registry, which also needs the
`rfd4_proteina` execution contract from
[plugin_contracts.json](../../examples/publication_campaign/plugin_contracts.json)
([runtime registry](../../docs/running.md#runtime-registry), [plugins](../../docs/plugins.md)).
For example, in a study copied from `examples/publication_campaign`:

```bash
runtime="$RFD4_HOME/methods_runtime.rfd4_proteina.json"   # or the combined file
jq -s --arg path "$runtime" --arg sha "$(sha256sum "$runtime" | cut -d' ' -f1)" \
  '(.[0] | del(.notes)) * {methods: {rfd4_proteina: .[1].methods.rfd4_proteina},
                           methods_runtime: {path: $path, sha256: $sha}}' \
  runtime_registry.json plugin_contracts.json > runtime_registry.rfd4.json
```

Pass it to `trex prepare --runtime-registry` and add `rfd4_proteina` to
`run.enabled_families`; `trex prepare` copies the runtime file into the run. For the
standalone check below, export the file's path as `TREX_METHODS_RUNTIME` instead. Add
`gpu_qualification` to the entry only for `trex prepare --certify`.

### 5. Check

With the controller environment active, in the T-REX checkout:

```bash
trex-backend list | grep rfd4_proteina
export TREX_METHODS_RUNTIME="$RFD4_HOME/methods_runtime.rfd4_proteina.json"
TREX_DISABLE_ENTRYPOINT_BACKENDS=1 \
TREX_BACKEND_PLUGINS=trex_rfd4_proteina.adapter:create_adapter trex-backend validate
```

Expected output (`validate` checks the checkout commit, re-hashes the weights and imports
the native environment; no GPU needed):

```text
rfd4_proteina	extension	generator	available	7 parameters
OK	rfd4_proteina	Pinned source and checkpoint hashes verified; certification not requested
Validated 1 backend extension(s).
```

The two variables limit the check to this plugin; plain `trex-backend validate` checks every
installed plugin and stops at the first failure.

## Pins

| Item | Value |
|---|---|
| Source | tag `v0.0.3`, commit `bc004fe61811225b83ef5a815963dfed47dd3639` (tracked files must be unmodified) |
| Weights | Hugging Face `nvidia/RFD4-Proteina` at revision `a06e2509c7033b010fc43614e9fd840303588502` (upstream `configs/inference.yaml`); local bundle `config.json` + `model.safetensors` |
| Python / torch | CPython 3.12.10, torch 2.14.1+cu132 (upstream `setup.sh`, CUDA 13 route); Biopython comes with AtomWorks |

## Recipe

Official upstream protein-binder recipe; the binder sequence is the model's own (no
ProteinMPNN step). Non-default choices are exploratory, and native beam search is not exposed.
Details: [UPSTREAM_DEFAULTS.md](UPSTREAM_DEFAULTS.md).

## Action parameters

| Parameter | Values (default) |
|---|---|
| `num_samples` | 1–64 designs (8) |
| `recycle_preset` | `medium`, `low`, `high` (`medium`; `low`/`high` are exploratory) |
| `hotspot_atoms` | `exposed_sidechain`, `terminal_sidechain`, `whole_residue` (`exposed_sidechain`) |
| `backbone_tsr_k` | 1, 8, 16, 32 (16) |
| `latent_tsr_k` | 1, 2, 4, 8 (4) |
| `nsteps` | 40, 60, 80 (60) |
| `recycle_shape` | `front_loaded`, `flat` (`front_loaded`) |

## Inputs and limits

- Target: one to three chains, written as mmCIF with AtomWorks (`parse` + `to_cif_file`,
  upstream FAQ), residues renumbered 1..n per chain so `label_seq_id` equals the contig and
  selection numbering; no atom is added. Chains with numbering gaps, insertion codes,
  CA-CA breaks > 4.2 A or non-standard residues are refused. Forbidden surfaces are not supported.
- Binder length: 10–250 residues. Target plus the longest binder must fit in 1024 tokens
  (upstream's largest compiled length); `total_tokens > 384` (the training crop) is recorded
  as `beyond_training_crop`.
- Hotspots (optional): residue-level author hotspots become atom selections chosen only among
  atoms present with coordinates (truncated residues are recorded in
  `hotspot_from_truncated_residue`).

## Run and outputs

`rfd4-generate` runs with `PYTHONPATH` removed, Hydra output inside the launch, offline
weights and the persistent compile blob. Designs are published only after a successful exit,
indexed by their upstream example id (`binder_<i>`), each rigidly framed onto the input
target (no atom replaced). Invalid or missing designs are listed in `rejected_outputs.json`.

Per launch: `rfd4_input.json`, `rfd4_hotspots.json`, `rfd4_sampling.json` (effective
settings, schedule, total passes and preset-file hash), `rfd4_target.cif` and
`native_pipeline.log`. Per design: `framed_<i>.cif`, `complex_<i>.pdb`, `assessment_<i>.json`
and `completed_<iiii>.json`. Native metrics:
`rfd4_proteina_target_backbone_ca_rmsd_angstrom`,
`rfd4_proteina_target_backbone_ca_max_displacement_angstrom` and, when the binder contacts
the target, `rfd4_proteina_target_interface_sidechain_rmsd_angstrom`. They are geometry
diagnostics, not confidence or affinity.

## Tests

`tests/test_rfd4_contract.py` (CPU fixtures; the CIF round trip runs when `TREX_RFD4_PYTHON` names the
runtime interpreter). They exercise I/O and contracts, not model quality or GPU execution.

## Licence

See the upstream licence of RFD4-Proteina and of its model weights.
