# trex-rfd4-proteina: details

Background for the [README](README.md): installation notes, the runtime entry, recipe,
inputs, outputs and tests.

## Installation notes

The adapter registers the family `rfd4_proteina` (`trex.backends` entry point
`rfd4_proteina = trex_rfd4_proteina.adapter:create_adapter`); running it needs the native
environment, the weights and the runtime entry. Setup needs Linux x86_64, `git`, `curl`,
`jq` and [uv](https://docs.astral.sh/uv/), and about 10 GB of disk (environment 7.5 GB,
weights 1.7 GB; the uv download cache adds about 8 GB until cleaned).

### Native environment

Upstream source at tag `v0.0.3` and its own setup script (CUDA 13 route; it creates
`.venv` inside the checkout). For a CUDA 12 driver, follow the manual install in upstream
`docs/installation.rst` with `uv pip install --no-sources --torch-backend cu126 -e '.[all-cuda12]'`.

Do not edit tracked files in the checkout: T-REX refuses a checkout whose `HEAD` is
not `bc004fe6…` or whose tracked files are modified. The interpreter
`RFD4-Proteina-bc004fe6/.venv/bin/python` must import `rfproteina` from the checkout's
`src/` together with `torch`, `cuequivariance_torch`, `atomworks` and `Bio`, and have the
`rfd4-generate` script next to it; `setup.sh` provides all of this.

### Weights

The model bundle (`config.json` + `model.safetensors`) at the Hugging Face revision that
upstream pins (`configs/inference.yaml`, `hf_ckpt_revision`); T-REX runs it offline.

### Runtime entry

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
| `repo` | The checkout |
| `python` | Its `.venv/bin/python` (not a resolved symlink: `rfd4-generate` is looked up next to it) |
| `model_bundle` | The weight folder |
| `hf_revision` | The 40-character weight revision of the bundle |
| `compile_cache_blob` | Base path of upstream's persistent `torch.compile` cache. Nothing to create beforehand: upstream writes `<dir>/<user>/<name>.inference.<torch version>` after the first launch and reuses it later, which saves the compile time of shapes already seen. Use a persistent, writable folder |
| `assets` | Absolute path → SHA256 of both bundle files; T-REX verifies them before each launch |

All paths are absolute and must be visible from the GPU nodes.

To combine it with the entries of other plugins into one file:
`jq -s '{methods: (map(.methods) | add)}' methods_runtime.*.json > methods_runtime.json`.

A campaign reads this file through its runtime registry, which also needs the
`rfd4_proteina` execution contract from
[plugin_contracts.json](../../examples/publication_campaign/plugin_contracts.json)
([runtime registry](../../docs/running.md#runtime-registry), [plugins](../../docs/plugins.md)).
For example, for an RFD4-only campaign in a study copied from
`examples/publication_campaign`:

```bash
runtime="$RFD4_HOME/methods_runtime.rfd4_proteina.json"   # or the combined file
jq -s --arg path "$runtime" --arg sha "$(sha256sum "$runtime" | cut -d' ' -f1)" \
  '(.[0] | del(.notes)) * {methods: {rfd4_proteina: .[1].methods.rfd4_proteina},
                           methods_runtime: {path: $path, sha256: $sha}}' \
  runtime_registry.json plugin_contracts.json > runtime_registry.rfd4.json
```

Pass it to `trex prepare --runtime-registry` and add `rfd4_proteina` to
`run.enabled_families`; `trex prepare` copies the runtime file into the run. For the
standalone check, export the file's path as `TREX_METHODS_RUNTIME` instead. Add
`gpu_qualification` to the entry only for `trex prepare --certify`.

### Check

`validate` checks the checkout commit, re-hashes the weights and imports the native
environment; no GPU is needed. The two variables limit the check to this plugin; plain
`trex-backend validate` checks every installed plugin and stops at the first failure.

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

## Inputs and limits

- Target: one to three chains, written as mmCIF with AtomWorks (`parse` + `to_cif_file`,
  upstream FAQ), residues renumbered 1..n per chain so `label_seq_id` equals the contig and
  selection numbering; no atom is added. Chains with numbering gaps, insertion codes,
  CA-CA breaks > 4.2 A or non-standard residues are refused. Forbidden surfaces are not supported.
- Binder length: 10–250 residues. Target plus the longest binder must fit in 1024 tokens
  (upstream's largest compiled length); `total_tokens > 384` (the training crop) is recorded
  as `beyond_training_crop`.
- Hotspots (optional): each author hotspot residue is marked whole, as upstream selects
  residue hotspots: all its heavy atoms present with coordinates (truncated residues are
  recorded in `hotspot_from_truncated_residue`).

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
