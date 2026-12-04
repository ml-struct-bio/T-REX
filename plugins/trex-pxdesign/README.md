# PXDesign method plugin

This plugin adds the official PXDesign `pipeline --preset extended` as a T-REX generator,
registered as family `pxdesign` (`trex.backends` entry point
`pxdesign = trex_pxdesign.adapter:create_adapter`). It does not modify T-REX's canonical AF2
SU rule. The native AF2-IG and Protenix values are diagnostic evidence; T-REX evaluates the
selected complexes independently with canonical AF2.

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-pxdesign
```

For checks in a shell, such as `trex-backend list`, you can register it with
`TREX_BACKEND_PLUGINS=trex_pxdesign.adapter:create_adapter` instead (not both). Do not set this
variable in an installation profile: `trex prepare` sets it for the run and rejects a profile
that sets it.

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
  ranked outputs sent to canonical AF2, capped at the raw sample count. The full upstream
  ranking stays in the hashed native summary.
- Diffusion `nsteps` is 200/400/600 (default 400); 200 and 600 are exploratory choices, not
  proven improvements. BF16, fast layer normalization, DeepSpeed Evo attention, AF2-IG and
  Protenix extended evaluation remain unchanged.
- Each launch designs one exact binder length (native range 10–250). The Planner may propose
  an exact integer, an inclusive `binder_length: [min, max]`, or omit the length. For a range
  or omission the candidate builder samples one integer uniformly within the campaign
  sampling domain and any proposed range, using the campaign seed and proposal identity. The
  Supervisor sees the resolved integer. The adapter takes that exact length and records it in
  `pxdesign_input_metadata.json`.
- Ranked output chain IDs are decoded by full target sequence, never by assuming A or B. An
  invalid or partial target, binder length or metric is rejected with a reason in
  `rejected_outputs.json`.

## Runtime setup

PXDesignBench requires the GPU-binding overlay pinned in
`config/reproducibility/runtime_overlays.json`. Apply it to a private checkout at
the overlay's base commit, `f6d0d72496c23ca1374df5943754f3454ae8c549`, with
`python -m trex.runtime_overlays pxdesignbench_gpu /path/to/private/PXDesignBench`.
The native interpreter must import this patched checkout, and its source files
(including `tools/base.py`) must be included in the asset hashes. Do not patch a shared
installation that other runs use. AF2 and ProteinMPNN child launchers then resolve local
CUDA indices through the inherited device mask: worker mask `3` plus local index `0` stays
on GPU `3`. Out-of-range indices fail instead of selecting another GPU, and preflight
rejects the unpatched dependency.

The native runtime is an operator-owned JSON file with a `methods.pxdesign`
entry. It requires the standard native-method fields `repo` (clean PXDesign checkout at the
pinned commit), `python` and `assets` (plus `gpu_qualification` when certifying), and:

- `target_msas`: mapping from SHA256(sequence) to `{sequence, msa_dir, msa_mode}`. Every
  distinct physical target sequence must be present, and every MSA query must match it
  exactly. `msa_mode` is `searched` (the MSA must contain homologs) or
  `query_only_fallback` (it must contain only the query). Root-level
  `target_sequence`/`msa_dir`/`msa_mode` keys are rejected.
- Each `msa_dir`: `pairing.a3m` and `non_pairing.a3m`, each starting with the exact target
  query. Use the official MSA preparation route; do not duplicate a single file as a
  synthetic paired MSA.
- `checkpoint_dir`: includes `pxdesign_v0.1.0.pt`.
- `tool_weights_root`: contains `af2/` and `mpnn/`.
- `af2_params_dir`: exactly `<tool_weights_root>/af2`, with `params_model_1.npz` and
  `params_model_{1..5}_ptm.npz`.
- `mpnn_weights_dir`: exactly `<tool_weights_root>/mpnn`, with `vanilla_model_weights/v_48_020.pt`.
- `protenix_checkpoint_dir`: includes `protenix_base_default_v0.5.0.pt`,
  `protenix_mini_default_v0.5.0.pt` and `protenix_mini_tmpl_v0.5.0.pt`. The official startup
  checks all three, even though extended evaluation uses the base model.
- `ccd_dir`: preinstalled Protenix CCD cache.
- `jax_cudnn_dir`: separately staged cuDNN 9.1 libraries (`libcudnn.so.9`) for JAX. The Torch
  environment keeps its own cuDNN 8 libraries.
- `cuda_home`: local CUDA toolkit with `nvcc`; `nvidia_package_root`: CUDA wheel
  include/library directories (cuBLAS, cuSOLVER, cuDNN, cuRAND, cuSPARSE, cuFFT headers);
  `cuda_link_lib`: directory with an unversioned `libcurand.so` symlink to
  `<nvidia_package_root>/curand/lib/libcurand.so.10`; `cutlass_path`: official CUTLASS
  v3.5.1 checkout (commit `f7b19de32c5d1f3cedfc735c2849f12b537522ee`). The native
  environment must provide `ninja`; the plugin adds its `bin` and the CUDA `bin` to the
  worker `PATH`.

The `assets` map must include a SHA256 for every file under `checkpoint_dir`,
`af2_params_dir`, `mpnn_weights_dir`, `protenix_checkpoint_dir`, `ccd_dir` and each `msa_dir`,
for every file directly in `jax_cudnn_dir`, and for the installed PXDesignBench files checked in
`adapter.py`. The CUDA and CUTLASS paths (`cuda_home`, `nvidia_package_root`, `cuda_link_lib`,
`cutlass_path`) are checked, not hashed. Complete first-run automatic
downloads before use ([Weights](#weights) lists them). Runtime preflight checks imports, source revision, a clean PXDesign
checkout, assets and the exact MSA queries. With `trex prepare --certify` it also requires a
GPU receipt bound to this plugin and host revision.

For a prepared run, list this file in the runtime registry as
`"methods_runtime": {"path": "<absolute path>", "sha256": "<SHA256>"}`
([runtime registry](../../docs/running.md#runtime-registry)). `trex prepare` copies it into the
run and sets `TREX_METHODS_RUNTIME` to the copy; it rejects an installation profile that sets
`TREX_METHODS_RUNTIME`. For standalone checks such as `trex-backend validate` or
`trex-methods check`, export `TREX_METHODS_RUNTIME` with the file's path in the shell.

To be selected by `trex prepare`, the family also needs an execution contract,
`methods.pxdesign.execution_contract`, in the runtime registry. The contract may narrow the
parameter ranges above; the LLMs can only choose values inside the contract's ranges.
[plugin_contracts.json](../../examples/publication_campaign/plugin_contracts.json) has an
example.

Keep `TMPDIR` at most 73 characters: PXDesign imports Protenix, which makes a longer `TMPDIR`
hang the worker, so `trex prepare` refuses longer values
([installation profile](../../docs/running.md#installation-profile)).

Campaign `target.msa.<chain>` takes `unpaired`, optional `paired` and optional
`pxdesign_unpaired` A3M paths. Add `pxdesign_msa_mode: query_only_fallback` explicitly for a
query-only chain; omission means `searched`. An absent paired alignment is represented by its
query, never by fabricated homolog pairing. If the campaign sets `target.msa`, prepare replaces
`target_msas` with records built from those alignments in a run-local copy of the runtime file.

## Weights

T-REX does not redistribute weights; download them from upstream. The URLs below are the ones
the pinned PXDesign commit uses: `download_tool_weights.sh` (AF2, ProteinMPNN, CCD cache) and
`URL` in `pxdesign/utils/infer.py` (checkpoints that upstream otherwise downloads on its first
run). The PXDesign object-storage URLs carry no revision and upstream publishes no checksums for
them, so record the SHA256 of every downloaded file in `assets`.

```bash
W=<tool_weights_root>    # af2/ and mpnn/
D=<pxdesign_data>        # checkpoint/ and ccd/
mkdir -p "$W/af2" "$W/mpnn" "$D/checkpoint" "$D/ccd"

# AlphaFold2 parameters (all 15 params_model_*.npz plus LICENSE)
curl -L -o "$W/alphafold_params_2022-12-06.tar" https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
tar -xf "$W/alphafold_params_2022-12-06.tar" -C "$W/af2" && rm "$W/alphafold_params_2022-12-06.tar"

# ProteinMPNN weights; upstream copies these three folders from a fresh clone, whose HEAD is this commit
git clone https://github.com/dauparas/ProteinMPNN ProteinMPNN-8907e667
git -C ProteinMPNN-8907e667 checkout 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
cp -r ProteinMPNN-8907e667/{ca_model_weights,soluble_model_weights,vanilla_model_weights} "$W/mpnn/"

# PXDesign and Protenix v0.5.0 checkpoints
for name in pxdesign_v0.1.0 protenix_base_default_v0.5.0 protenix_mini_default_v0.5.0 protenix_mini_tmpl_v0.5.0; do
  curl -L -o "$D/checkpoint/$name.pt" "https://pxdesign.tos-cn-beijing.volces.com/release_model/$name.pt"
done

# CCD cache
for name in components.v20240608.cif components.v20240608.cif.rdkit_mol.pkl clusters-by-entity-40.txt; do
  curl -L -o "$D/ccd/$name" "https://pxdesign.tos-cn-beijing.volces.com/release_data/$name"
done
```

Then set `tool_weights_root=<W>`, `af2_params_dir=<W>/af2`, `mpnn_weights_dir=<W>/mpnn`,
`checkpoint_dir` and `protenix_checkpoint_dir` both to `<D>/checkpoint`, and `ccd_dir=<D>/ccd`.
Use one checkpoint directory: upstream startup looks for the three Protenix checkpoints next to
`pxdesign_v0.1.0.pt` (in `--load_checkpoint_dir`) and downloads any that are missing. It
likewise downloads the three CCD files into `ccd_dir` (`PROTENIX_DATA_ROOT_DIR`) when they are
absent. Expected sizes: `pxdesign_v0.1.0.pt` 556,554,618 B, `protenix_base_default_v0.5.0.pt`
1,474,265,486 B, `protenix_mini_default_v0.5.0.pt` 537,049,294 B,
`protenix_mini_tmpl_v0.5.0.pt` 537,487,513 B, `components.v20240608.cif` 427,767,290 B,
`components.v20240608.cif.rdkit_mol.pkl` 125,903,802 B, `clusters-by-entity-40.txt`
21,699,572 B, the AF2 archive 5,587,968,000 B. The AF2 files can be checked against the SHA256
values T-REX records (from the T-REX checkout):

```bash
jq -r '.files[] | "\(.sha256)  \(.path)"' config/reproducibility/af2_parameters_manifest.json \
  | (cd <tool_weights_root>/af2 && sha256sum -c -)
```

`vanilla_model_weights/v_48_020.pt` at that ProteinMPNN commit has SHA256
`c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd` (6,681,301 B).

Licences: AlphaFold2 parameters CC BY 4.0 (DeepMind); ProteinMPNN MIT; PXDesign is Apache 2.0
and Protenix states Apache 2.0 for its code and model parameters. Check the upstream licences
before use.

## Outputs

Each launch writes `pxdesign_input.yaml`, `pxdesign_input_metadata.json`,
`native_pipeline.log` and the native tree under `native/` (ranked table
`native/design_outputs/trex_design/summary.csv`). Each ranked output within `return_topk`
yields `complex_<i>.pdb`, `assessment_<i>.json` and `completed_<iiii>.json` (only the
completion marker is zero-padded to four digits, for example `completed_0000.json`).

Native metrics are prefixed `pxdesign_`: `af2_iptm`, `af2_ipAE`, `af2_plddt`,
`af2_complex_pred_design_rmsd`, `ptx_iptm`, `ptx_iptm_binder`, `ptx_plddt`, `ptx_ptm_binder`,
plus launch-level `upstream_ranked_count`, `return_topk`, `upstream_pass_count` and
`upstream_pass_count_beyond_topk` (pass counts only when the summary has upstream success
columns). `ptx_iptm` is whole-complex confidence, including target-target interfaces;
`ptx_iptm_binder` is the pinned Protenix binder chain score (mean of its chain-pair ipTMs).
Their values can differ markedly for multichain targets. None of these is canonical SU or a
binding affinity. Native ranking and filters are unchanged.

Upstream recommends 10000+ designs over many launches for production use. See the upstream
licences of PXDesign, PXDesignBench, Protenix and the model weights.
