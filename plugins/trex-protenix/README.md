# trex-protenix

T-REX refilter plugin that evaluates one existing parent binder with Protenix-v2
([bytedance/Protenix](https://github.com/bytedance/Protenix), pinned commit
`4c355be4553512f72453ecbfb65e69f4c35d1413`). It registers family `protenix_v2` through the
`trex.backends` entry point `protenix_v2 = trex_protenix.adapter:create_adapter`. It is separate
from the built-in Protenix structure observation (`trex.observations.protenix`).

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-protenix
```

The evaluation is independent evidence about a parent complex; it does not create SU.

## Runtime

The native runtime is an operator-owned JSON file with a `methods.protenix_v2` entry:

- `repo` (clean checkout at the pinned commit; `protenix` must import from it), `python`,
  `assets` (path -> SHA256).
- `data_root` with `checkpoint/protenix-v2.pt`, `common/components.cif` and
  `common/components.cif.rdkit_mol.pkl` (all in `assets`); exported as `PROTENIX_ROOT_DIR`.
- `target_msas`: SHA256(target sequence) -> A3M path (in `assets`); the A3M query must equal
  the full target sequence. This maps each key to one A3M path. It is not the PXDesign
  `target_msas` format, and campaign `target.msa` does not fill it.
- `cuda_home` (with `bin/nvcc`), `cxx` (C++ compiler) and optional `cuda_include_dirs`
  (absolute directories); the interpreter's directory must contain `ninja`. Protenix may build
  its CUDA extension on first use, into the launch's `torch_extensions/`.
- Optional `ipsae_script` (asset-pinned) and, with `trex prepare --certify`, `gpu_qualification`.

### Weights

T-REX does not redistribute weights; download them from upstream. The pinned Protenix commit
reads them from `PROTENIX_ROOT_DIR` (`data_root`) and, in `runner/inference.py`
(`download_inference_cache`), downloads any that are missing from the URLs in
`protenix/web_service/dependency_url.py`. Besides the three files T-REX checks, that step also
fetches `common/clusters-by-entity-40.txt` and `common/obsolete_release_date.csv`, so download
them too for nodes without network access:

```bash
D=<data_root>
mkdir -p "$D/checkpoint" "$D/common"
for name in components.cif components.cif.rdkit_mol.pkl clusters-by-entity-40.txt obsolete_release_date.csv; do
  curl -L -o "$D/common/$name" "https://protenix.tos-cn-beijing.volces.com/common/$name"
done
```

Expected sizes: `components.cif` 490,777,362 B, `components.cif.rdkit_mol.pkl` 142,498,117 B,
`clusters-by-entity-40.txt` 21,699,572 B, `obsolete_release_date.csv` 134,716 B. These URLs
carry no revision and upstream publishes no checksums, so record the SHA256 of each file in
`assets`.

The checkpoint `checkpoint/protenix-v2.pt` comes from
`https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix-v2.pt` in the pinned code, but
T-REX could not verify that this URL serves the file to anonymous requests (it returned
HTTP 403 when checked). Try it first; otherwise check the
[Protenix repository](https://github.com/bytedance/Protenix) for the current download location.
Place the file at `<data_root>/checkpoint/protenix-v2.pt`:

```bash
curl -fL -o "$D/checkpoint/protenix-v2.pt" https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix-v2.pt
```

Protenix states Apache 2.0 for its code and model parameters; check the upstream licence before
use.

For a prepared run, list this file in the runtime registry as
`"methods_runtime": {"path": "<absolute path>", "sha256": "<SHA256>"}`
([runtime registry](../../docs/running.md#runtime-registry)). `trex prepare` copies it into the
run and sets `TREX_METHODS_RUNTIME` to the copy; it rejects an installation profile that sets
`TREX_METHODS_RUNTIME`. For standalone checks such as `trex-backend validate` or
`trex-methods check`, export `TREX_METHODS_RUNTIME` with the file's path in the shell.

To be selected by `trex prepare`, the family also needs an execution contract,
`methods.protenix_v2.execution_contract`, in the runtime registry. The contract may narrow the
parameters listed below; the LLMs can only choose values inside the contract's ranges.

## Inputs and protocol

- One parent complex: a single-chain target plus one binder of 25–250 residues; hotspots are
  not used. `num_evaluations` is fixed at 1.
- Native defaults: model `protenix-v2`, 10 cycles, 200 diffusion steps, one seed, five samples;
  target MSA, binder query only, no templates or paired MSA.

## Outputs

The five native poses (`native/trex_parent/seed_<seed>/predictions/`), `sample_<rank>.pdb`,
`ensemble.json` (all five samples) and one published evaluation: `complex_0.pdb`,
`assessment_0.json`, `completed_0000.json`. Metrics, prefixed `protenix_v2_`, describe the
rank-0 pose: `iptm`, `ptm`, `ranking_score`, `binder_plddt_fraction`, `native_clash_flag`,
`interchain_pae_mean_angstrom`, `interface_ca_contact_pairs_8A`,
`contact_pae_mean_angstrom_8A` (when contacts exist), `target_fit_ca_rmsd_angstrom`,
`binder_pose_ca_rmsd_angstrom` (against the parent pose) and, with `ipsae_script`,
`ipsae_pae10_dist10`. `ensemble_{min,median,max}_<metric>` summarise all five samples for
`iptm`, `binder_plddt_fraction`, `binder_pose_ca_rmsd_angstrom` and
`interchain_pae_mean_angstrom`.

## Licence

See the upstream licence of Protenix and its model weights.
