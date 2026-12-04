# trex-rfdiffusion3

T-REX generator plugin for RFdiffusion3 all-atom generation followed by binder-only
ProteinMPNN sequence design. It registers family `rfdiffusion3` through the `trex.backends`
entry point `rfdiffusion3 = trex_rfdiffusion3.adapter:create_adapter`.

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-rfdiffusion3
```

Upstream: RFdiffusion3 from [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry)
(pinned commit `0932f1cb165ae7d413c11b1a7acc04ee31758817`) and
[ProteinMPNN](https://github.com/dauparas/ProteinMPNN) at an operator-pinned commit. Native
scores are geometry diagnostics, not confidence or affinity; SU comes only from canonical AF2.

## Runtime

The native runtime is an operator-owned JSON file with a `methods.rfdiffusion3` entry:

- `repo` (clean Foundry checkout at the pinned commit; `rfd3` must import from
  `models/rfd3/src/rfd3`, and `foundry`, `torch` and `Bio` must import), `python`, `assets`
  (path -> SHA256).
- `checkpoint`: RFdiffusion3 checkpoint file (in `assets`).
- `mpnn_repo`: ProteinMPNN checkout with `protein_mpnn_run.py`, `protein_mpnn_utils.py` and
  `vanilla_model_weights/v_48_020.pt` (all in `assets`); `mpnn_revision`: its 40-character
  commit, which must match and have no local changes.
- `gpu_qualification` when using `trex prepare --certify`.

### Weights

T-REX does not redistribute weights; download them from upstream.

- RFdiffusion3 checkpoint: the pinned Foundry commit registers `rfd3` as
  `https://files.ipd.uw.edu/pub/rfd3/rfd3_foundry_2025_12_01_remapped.ckpt`, saved as
  `rfd3_latest.ckpt` (`src/foundry/inference_engines/checkpoint_registry.py`); upstream's
  `foundry install rfd3 --checkpoint-dir <dir>` downloads the same file. The URL carries no
  revision and the registry records no checksum (2,690,316,669 B), so record its SHA256 in
  `assets`.
- ProteinMPNN: `git clone` the official repository. Its weights are in the repository; commit
  `8907e6671bfbfc92303b5f79c4b5e6ce47cdef57` (the latest commit, also used for T-REX's own
  ProteinMPNN asset) has `vanilla_model_weights/v_48_020.pt` with SHA256
  `c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd` (6,681,301 B).

```bash
mkdir -p <checkpoint_dir>
curl -L -o <checkpoint_dir>/rfd3_latest.ckpt https://files.ipd.uw.edu/pub/rfd3/rfd3_foundry_2025_12_01_remapped.ckpt
git clone https://github.com/dauparas/ProteinMPNN ProteinMPNN-8907e667
git -C ProteinMPNN-8907e667 checkout 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
sha256sum ProteinMPNN-8907e667/vanilla_model_weights/v_48_020.pt
```

Then set `checkpoint=<checkpoint_dir>/rfd3_latest.ckpt`, `mpnn_repo` to the ProteinMPNN
checkout and `mpnn_revision=8907e6671bfbfc92303b5f79c4b5e6ce47cdef57`.

Foundry is BSD 3-Clause and ProteinMPNN is MIT; check the upstream terms for the RFdiffusion3
weights before use.

For a prepared run, list this file in the runtime registry as
`"methods_runtime": {"path": "<absolute path>", "sha256": "<SHA256>"}`
([runtime registry](../../docs/running.md#runtime-registry)). `trex prepare` copies it into the
run and sets `TREX_METHODS_RUNTIME` to the copy; it rejects an installation profile that sets
`TREX_METHODS_RUNTIME`. For standalone checks such as `trex-backend validate` or
`trex-methods check`, export `TREX_METHODS_RUNTIME` with the file's path in the shell.

To be selected by `trex prepare`, the family also needs an execution contract,
`methods.rfdiffusion3.execution_contract`, in the runtime registry. The contract may narrow the
parameters listed below; the LLMs can only choose values inside the contract's ranges.

## Inputs and parameters

- Target: one to three chains, the full structure with fixed sequence and atoms; each chain
  must have contiguous residue numbering. Hotspots are optional author tokens; forbidden
  surfaces are not supported.
- Binder length: 10–250 residues.
- `num_samples`: 1–64 designs (default 8, the upstream engine default of 8 × 1 batch); other
  counts use the largest diffusion batch ≤ 8 that divides the count.
- `sampler_preset`: `binder_recommended` (default; step_scale 3, gamma_0 0.2), `step_2p5`,
  `step_3p5`, `gamma_0p1`, `gamma_0p3`. The variants change one value each and are exploratory.
- ProteinMPNN: model `v_48_020`, one sequence per backbone, temperature 0.1, no backbone noise.

## Outputs

`rfd3_input.json`, the native outputs under `native/`, and per design `native_<i>.cif`,
`backbone_<i>.pdb`, `mpnn_<i>/`, `redesigned_<i>.pdb` (binder backbone only after sequence
design), `complex_<i>.pdb`, `assessment_<i>.json` and `completed_<iiii>.json` (only the
completion marker is zero-padded to four digits, for example `completed_0000.json`). The launch fails if the output count differs from `num_samples` or if a design's
fixed target moved by more than 0.25 Å CA RMSD (or 0.5 Å for any CA) after rigid alignment.
Metrics: `rfdiffusion3_n_chainbreaks`,
`rfdiffusion3_max_ca_deviation`, `rfdiffusion3_fixed_target_ca_rmsd_angstrom` and
`rfdiffusion3_fixed_target_ca_max_displacement_angstrom`.

## Licence

See the upstream licences of Foundry/RFdiffusion3, ProteinMPNN and their model weights.
