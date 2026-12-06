# trex-pxdesign: details

Background for the [README](README.md): installation notes, the runtime entry, other
targets, scientific choices and outputs.

## Installation notes

### Adapter

The adapter registers the `trex.backends` entry point
`pxdesign = trex_pxdesign.adapter:create_adapter`. For checks in a shell, such as
`trex-backend list`, you can register it with
`TREX_BACKEND_PLUGINS=trex_pxdesign.adapter:create_adapter` instead (not both). Do not set this
variable in an installation profile: `trex prepare` sets it for the run and rejects a profile
that sets it.

### Native environment

The commands follow the upstream `install.sh` of PXDesign at the pinned commit (Python 3.11,
PyTorch 2.3.1 CUDA 12.1 wheels, Protenix `v0.5.0+pxd`, JAX 0.4.29, NumPy 1.26.3, CUTLASS v3.5.1),
with five differences: PXDesignBench is a private checkout with the T-REX GPU-binding overlay,
ColabDesign is pinned (upstream installs its current `HEAD`), a few unpinned dependencies are
pinned to versions that still work with JAX 0.4.29 and NumPy 1.26.3, cuDNN 9.1 for JAX is
staged in its own directory instead of `conda install cudnn`, and a `libcurand.so` linker alias
is added. You need conda (or mamba/micromamba, as upstream supports), and a CUDA 12 toolkit with
`nvcc` that the GPU nodes can read, for example `/usr/local/cuda-12.6` or the `CUDA_HOME` of a
site `cudatoolkit/12.x` module (verified with 12.6). The installs take about 10 minutes.

The overlay command prints `applied` (or `already_applied`). It refuses any checkout other
than base commit `f6d0d72496c23ca1374df5943754f3454ae8c549` or one with other changes. Do not
patch a shared PXDesignBench installation that other runs use. With the overlay, the AF2 and
ProteinMPNN child launchers resolve local CUDA indices through the inherited device mask
(worker mask `3` plus local index `0` stays on GPU `3`); out-of-range indices fail instead of
selecting another GPU, and preflight rejects the unpatched package.

### Weights

T-REX does not redistribute weights; download them from upstream. The URLs are the ones
the pinned PXDesign commit uses: `download_tool_weights.sh` (AF2, ProteinMPNN, CCD cache) and
`URL` in `pxdesign/utils/infer.py` (checkpoints that upstream otherwise downloads on its first
run). The PXDesign object-storage URLs carry no revision and upstream publishes no checksums for
them; the runtime entry records the SHA256 of every file.

Use one checkpoint directory for all four `.pt` files: upstream startup looks for the three
Protenix checkpoints next to `pxdesign_v0.1.0.pt` and downloads any that are missing (GPU nodes
often have no network). It likewise needs the three CCD files in `ccd_dir`.

### Target MSA

PXDesign needs a homology-searched MSA for every distinct target chain sequence: a directory
with `non_pairing.a3m` and `pairing.a3m`, each starting with the exact target sequence.
Upstream's `pxdesign prepare-msa` submits to the PXDesign MSA server, which as of December 2026
accepts no new submissions; the command then writes a query-only MSA without failing, which
preflight rejects in `searched` mode. Use any search that writes an A3M whose first record is
the target sequence (ColabFold MMseqs2 server, HHblits, jackhmmer). The README uses the public
ColabFold server for the CD45 example target. For a single-chain target `pairing.a3m` holds
only the query, as T-REX itself writes when a campaign gives no paired alignment.

The ColabFold server is a shared, rate-limited service; send one search at a time. If the
status shows `ERROR`, stop the loop and resubmit later.

### Runtime entry

The native runtime is an operator-owned JSON file with a `methods.pxdesign` entry; the runtime
registry's `methods_runtime` points to it ([plugins](../../docs/plugins.md)). Its `assets` hold
the SHA256 of every file that preflight checks: every file under the checkpoint, CCD, AF2,
ProteinMPNN and MSA directories, every file directly in `jax_cudnn_dir`, and six installed
PXDesignBench source files. Asset keys are resolved absolute paths.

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

Keep `TMPDIR` at most 73 characters in the installation profile: PXDesign imports Protenix,
which makes a longer `TMPDIR` hang the worker, so `trex prepare` refuses longer values
([installation profile](../../docs/running.md#installation-profile)).

## Other targets

Repeat the MSA commands for each target and add its record to `target_msas` (and its files to
`assets`), or give the alignments in the campaign: `target.msa.<chain>` takes `unpaired`,
optional `paired` and optional `pxdesign_unpaired` A3M paths, and
`pxdesign_msa_mode: query_only_fallback` for a query-only chain (omitted means `searched`). An
absent paired alignment is represented by its query, never by fabricated homolog pairing. If
the campaign sets `target.msa`, prepare replaces `target_msas` with records built from those
alignments in a run-local copy of the runtime file; the operator file still needs one valid
record for `trex-backend validate`
([target MSAs](../../docs/new_target.md#target-msas-pxdesign-and-optional-predictors)).
Without `target.msa`, prepare fails if the runtime's `target_msas` do not match the
campaign target.

## Use in a campaign

Add PXDesign's execution contract from
[plugin_contracts.json](../../examples/publication_campaign/plugin_contracts.json) and the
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
