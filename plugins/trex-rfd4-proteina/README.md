# trex-rfd4-proteina

T-REX generator plugin for [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina),
registered as family `rfd4_proteina` (`trex.backends` entry point
`rfd4_proteina = trex_rfd4_proteina.adapter:create_adapter`). RFD4-Proteina co-designs
binder sequence and structure; native outputs carry geometry diagnostics only, and
every design goes to canonical AF2 (`structure_refilter`) for SU.

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-rfd4-proteina
```

Installing registers the family; running it needs the native runtime below. GPU
qualification receipts are required only with `trex prepare --certify`.

## Pins

| Item | Value |
|---|---|
| Source | tag `v0.0.3`, commit `bc004fe61811225b83ef5a815963dfed47dd3639` (tracked files must be unmodified) |
| Weights | Hugging Face `nvidia/RFD4-Proteina` at revision `a06e2509c7033b010fc43614e9fd840303588502` (upstream `configs/inference.yaml:29-30`); local bundle `config.json` + `model.safetensors` (sha256 `5b549dd6…68fb0`, 1,742,660,596 B) |
| Python / torch | CPython 3.12.10, torch 2.14.1+cu132 (upstream `setup.sh`, CUDA 13 route); Biopython comes with AtomWorks |

## Native install

```bash
git clone https://github.com/RosettaCommons/RFD4-Proteina RFD4-Proteina-bc004fe6
git -C RFD4-Proteina-bc004fe6 checkout bc004fe61811225b83ef5a815963dfed47dd3639
cd RFD4-Proteina-bc004fe6 && bash setup.sh --skip-weights --skip-search-envs --skip-benchmarks   # CUDA 13
# CUDA 12 instead: uv venv --seed --python '>=3.12,<=3.12.10' .venv && source .venv/bin/activate &&
#   python -m pip install "uv>=0.13.4" && uv pip install --no-sources --torch-backend cu126 -e '.[all-cuda12]'
curl -L -o <bundle>/config.json      https://huggingface.co/nvidia/RFD4-Proteina/resolve/a06e2509c7033b010fc43614e9fd840303588502/config.json
curl -L -o <bundle>/model.safetensors https://huggingface.co/nvidia/RFD4-Proteina/resolve/a06e2509c7033b010fc43614e9fd840303588502/model.safetensors
```

The runtime interpreter must import `rfproteina` from the checkout's `src/` (editable
install) together with `torch`, `cuequivariance_torch`, `atomworks` and `Bio`, and
provide the `rfd4-generate` console script next to it.

The native runtime is an operator-owned JSON file with this entry:
`{"methods": {"rfd4_proteina": {"repo", "python", "model_bundle", "hf_revision",
"compile_cache_blob", "assets": {<path>: <sha256>}}}}`. `hf_revision` is the 40-character
weight revision; `assets` must include both bundle files; `compile_cache_blob` is the
persistent `torch.compile` cache file. Add `gpu_qualification` when certifying.

For a prepared run, list this file in the runtime registry as
`"methods_runtime": {"path": "<absolute path>", "sha256": "<SHA256>"}`
([runtime registry](../../docs/running.md#runtime-registry)). `trex prepare` copies it into the
run and sets `TREX_METHODS_RUNTIME` to the copy; it rejects an installation profile that sets
`TREX_METHODS_RUNTIME`. For standalone checks such as `trex-backend validate` or
`trex-methods check`, export `TREX_METHODS_RUNTIME` with the file's path in the shell.

To be selected by `trex prepare`, the family also needs an execution contract,
`methods.rfd4_proteina.execution_contract`, in the runtime registry. The contract may narrow the
[action parameters](#action-parameters); the LLMs can only choose values inside the contract's
ranges. [plugin_contracts.json](../../examples/publication_campaign/plugin_contracts.json) has an
example.

## Recipe

The official protein-binder recipe (upstream `docs/how-to/binder-in-10-lines.md`,
`docs/how-to/cookbook.md:50-66`): contig `"<lo>-<hi>, /0, A1-<n>[, /0, B1-<m>]"`; target backbone
`N,CA,C,O` in one internal-coordinate group (`C_CRDGRP`, free pose), target sequence (`C_SEQ`),
hotspot atoms (`C_HOT`); recycling `medium/front_loaded` (= default `thinking_medium`); no
refolding oracle (`'~metrics'`). The binder sequence is the model's own; there is no ProteinMPNN
step. Details and deviations: [UPSTREAM_DEFAULTS.md](UPSTREAM_DEFAULTS.md).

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

Larger TSR k sharpens more; k=1 removes that modality's sharpening, not stochastic
sampling. The plugin reads the pinned native recycle bands and apportions integer
widths with exact step and trunk-pass totals; low/medium/high average 2/3/5 trunk
passes per step, and 60 steps reproduce the native bands. Non-default choices are
exploratory. Native beam search is not exposed by this adapter.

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
and `completed_<iiii>.json` (only the completion marker is zero-padded to four digits, for
example `completed_0000.json`). Native metrics:
`rfd4_proteina_target_backbone_ca_rmsd_angstrom`,
`rfd4_proteina_target_backbone_ca_max_displacement_angstrom` and, when the binder contacts
the target, `rfd4_proteina_target_interface_sidechain_rmsd_angstrom`. They are geometry
diagnostics, not confidence or affinity.

## Tests

`tests/test_rfd4_contract.py` (CPU fixtures; the CIF round trip runs when `TREX_RFD4_PYTHON` names the
runtime interpreter). They exercise I/O and contracts, not model quality or GPU execution.

## Licence

See the upstream licence of RFD4-Proteina and of its model weights.
