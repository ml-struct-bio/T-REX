# trex-esmfold2

T-REX method plugin for ESMFold2 ([Biohub/esm](https://github.com/Biohub/esm), pinned commit
`43b4548b86762edfa747b07d5f440aad3c33acee`). It registers three families through the
`trex.backends` entry points in `pyproject.toml`:

| Family | Entry point | Role |
|---|---|---|
| `esmfold2_design` | `trex_esmfold2.adapter:design` | Generator: sequence-conditioned binder design with the upstream critic ensemble |
| `esmfold2_full` | `trex_esmfold2.adapter:full` | Refilter: Full ESMFold2 prediction of one existing parent complex |
| `esmfold2_fast` | `trex_esmfold2.adapter:fast` | Refilter: ESMFold2-Fast prediction of one existing parent complex |

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-esmfold2
```

All native scores are diagnostic; SU comes only from canonical AF2. `execution.require_esmfold2: true`
adds `esmfold2_full` to the enabled families.

## Runtime

`TREX_METHODS_RUNTIME` names an operator-owned JSON file with one `methods.<family>` entry per
family used. Each entry has `repo` (clean checkout at the pinned commit; `esm` must import from
it), `python`, `assets` (path -> SHA256 for every file used), `models` (model ID -> 40-character
Hugging Face commit), `hf_hub_cache` (offline cache whose `refs/main` matches each pinned commit;
every snapshot file must be in `assets`) and `ccd_path` (CCD dictionary, also in `assets`).
Optional keys: `ipsae_script` (asset-pinned ipSAE script, used by Full/Fast),
`design_source_overlay` (`esmfold2_design` only; an asset-pinned replacement for the upstream
`cookbook/tutorials/binder_design.py`, required for multichain targets) and `gpu_qualification`
(required with `trex prepare --certify`).

Required models: `esmfold2_full` needs `biohub/ESMFold2`, `esmfold2_fast` needs
`biohub/ESMFold2-Fast`, and `esmfold2_design` needs the four hero and fifteen scaling critic
models listed in `src/trex_esmfold2/constants.py`; all three also need `biohub/ESMC-6B`. The worker sets
`ESMCFOLD_CCD_PATH`, `HF_HUB_CACHE` and `HUGGINGFACE_HUB_CACHE` from the entry.

## esmfold2_design

- Target: one to three chains, full target sequence; no structure conditioning. Hotspots are
  optional and mapped to sequence positions. For repeated identical target chains, only the
  hotspots of the first copy that carries any are used; dropped hotspots are recorded.
- Binder: one exact length (25–250 residues) per launch. A proposal may give an integer, an
  inclusive range or no length; the candidate builder resolves a range or omission to one
  integer (deterministic from the campaign seed and proposal identity) before the Supervisor
  sees the candidate, and the adapter receives it as `(L, L)`.
- Parameters: `num_designs` 1–4 (default 1); `optimization_steps` 75, 150 or 225 (default 150).
- Outputs per design: the critic complexes (`<i>_<critic>.cif`), `critics_<i>.json`,
  `trajectory_<i>.json`; the `ESMFold2-Experimental` complex is the pose sent to canonical AF2.
  Metrics: `esmfold2_design_hero_iptm`, `esmfold2_design_final_loss`,
  `esmfold2_design_completed_critics`.

## esmfold2_full and esmfold2_fast

- Evaluate one parent binder against a single-chain target (sequence only, query-only MSA;
  20 loops, 200 sampling steps, one diffusion sample).
- Parameters: `critic_usage` `evaluation_only` (default) or `outer_loop_selection`, recorded with
  the result; neither makes the result held-out evidence.
- Outputs: `prediction.cif`, `prediction.pdb`, `confidence.npz`. Metrics (prefixed with the
  family name): `iptm`, `ptm`, `binder_plddt_fraction`, `interchain_pae_mean_angstrom`,
  `interface_ca_contact_pairs_8A`, `contact_pae_mean_angstrom_8A` (when contacts exist),
  `target_fit_ca_rmsd_angstrom`, `binder_pose_ca_rmsd_angstrom` (against the parent pose) and,
  with `ipsae_script`, `ipsae_pae10_dist10`.

Every completed output also has `complex_<i>.pdb`, `assessment_<i>.json` and
`completed_<i>.json` (index zero-padded to four digits).

## Licence

See the upstream licence of ESM and of each ESMFold2/ESM-C model.
