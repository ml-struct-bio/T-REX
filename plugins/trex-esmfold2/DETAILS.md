# trex-esmfold2: details

Background for the [README](README.md): installation notes, the runtime entry, the
`esmfold2_full` and `esmfold2_fast` refilters, inputs and outputs.

## Installation notes

Run the setup in one Bash shell on a machine with internet access, with `uv` and `jq` on
`PATH`; compute nodes need no internet. Disk: about 6 GB for the environment and 149 GB for
the `esmfold2_design` weights.

### Native environment

This is the upstream `pip install esm`, from the checkout, with the dependencies in its
`pyproject.toml` (including `torch` 2.11 with CUDA 13). `esmfold2_design` runs the upstream
`cookbook/tutorials/binder_design.py`, which imports `modal`; the script's other dependency,
`abnumber`, is used only for antibody binders and is not needed. Do not modify tracked files
in the checkout: T-REX rejects another commit or a modified checkout.

### Weights

T-REX does not redistribute weights. They come from the official
[biohub](https://huggingface.co/biohub) Hugging Face repositories at pinned commits, in an
offline cache. A download by commit does not write `refs/main`, which must equal the pinned
commit, so `fetch` writes it. `HF_HOME` keeps the Hugging Face download cache out of your home
directory.

The list holds `ESMC-6B`, the four hero and fifteen scaling critics (the required set in
`src/trex_esmfold2/constants.py`), then the fourteen ESM-C backbones that the scaling critics
load at run time (`esmc_id` in each critic's `config.json`; `base6B-step1500k` uses `ESMC-6B`).
Keep the backbone names as written: the critics use these IDs, Hugging Face redirects them to the
renamed repositories (`ESMC-300M-step250k` and so on), and the cache folders must use the IDs
the critics name. `ccd.pkl` is the CCD dictionary from `biohub/ESMFold2`.

### Runtime entry

The native runtime is a JSON file `{"methods": {"<family>": {...}}}` that the runtime registry
references. `models` comes from the model list, and `assets` holds the SHA256 of every snapshot
file and of `ccd.pkl` (preflight rejects a snapshot file that is not in `assets`). The result
has 34 `models` and 228 `assets`; shortened:

```json
{
  "methods": {
    "esmfold2_design": {
      "repo": "/absolute/path/to/esmfold2/esm",
      "python": "/absolute/path/to/esmfold2/env/bin/python",
      "hf_hub_cache": "/absolute/path/to/esmfold2/hf-cache",
      "ccd_path": "/absolute/path/to/esmfold2/ccd.pkl",
      "models": {
        "biohub/ESMC-6B": "af1602ba7406f521b11bf8f81d52af378cde09e4",
        "biohub/ESMFold2-Experimental-Fast": "ef1fbacdd089429397f09a2b7d9799197bc901f8"
      },
      "assets": {
        "/absolute/path/to/esmfold2/hf-cache/models--biohub--ESMC-6B/snapshots/af1602ba7406f521b11bf8f81d52af378cde09e4/config.json": "80ccf981fbbd4f9f0a64830a0b64f1c79ed0f629d3f3b95f4424fd73174ac540",
        "/absolute/path/to/esmfold2/ccd.pkl": "9ff44b1927c6b9198e38ffe0928706827a09a350c15530beeeabebfa88038fc5"
      }
    }
  }
}
```

| Key | Value |
|---|---|
| `repo` | Clean checkout at the pinned commit; `esm` must import from it |
| `python` | Interpreter of the ESMFold2 environment |
| `hf_hub_cache` | Offline cache; each model's `refs/main` equals its commit in `models` |
| `ccd_path` | CCD dictionary |
| `models` | Model ID -> 40-character Hugging Face commit |
| `assets` | Absolute path -> SHA256 of every snapshot file of `models`, of `ccd_path` and of the optional files below |
| `design_source_overlay` | Optional, `esmfold2_design` only: an operator-provided replacement for the upstream `cookbook/tutorials/binder_design.py`. Required for multichain targets; T-REX does not ship one. Single-chain targets, such as the CD45 example, need none |
| `ipsae_script` | Optional, `esmfold2_full` and `esmfold2_fast` only: the ipSAE script |
| `gpu_qualification` | Required only with `trex prepare --certify` |

Write every path the same way in all keys. To combine plugins in one runtime file, merge their
files, for example `jq -s '.[0] * .[1]' esmfold2.json other.json`. The runtime registry records
the file's SHA256, so rebuild the registry after any change
([runtime registry](../../examples/publication_campaign/README.md#runtime-registry-for-the-plugins)).
At launch the worker runs offline and sets `ESMCFOLD_CCD_PATH`, `HF_HUB_CACHE` and
`HUGGINGFACE_HUB_CACHE` from the entry.

### Check

Validation reads every asset and takes a few minutes. The two variables limit
`trex-backend validate` to `esmfold2_design`. Without them it checks every installed plugin
family and stops at the first failure, for example
`FAIL esmfold2_fast KeyError: 'esmfold2_fast'` when the runtime file has no entry for that family.
`trex-methods check esmfold2_design` runs the same single-family check.

## Install esmfold2_full or esmfold2_fast

Steps 1 and 2 of the README setup are the same. In step 3, use a model list with `ESMC-6B` and
the folding model in place of `esmfold2_design.models`:

```bash
printf '%s\n' 'ESMC-6B af1602ba7406f521b11bf8f81d52af378cde09e4' \
  'ESMFold2 69869f737beffec5294845ede23db5fc0b4f509e' > "$ESM_ROOT/esmfold2_full.models"
printf '%s\n' 'ESMC-6B af1602ba7406f521b11bf8f81d52af378cde09e4' \
  'ESMFold2-Fast 45fe8656f5b3ef493c17fcf9abe9a2968902e712' > "$ESM_ROOT/esmfold2_fast.models"
while read -r name commit; do fetch "$name" "$commit"; done < "$ESM_ROOT/esmfold2_full.models"   # or esmfold2_fast.models
```

In step 4, set `FAMILY=esmfold2_full` (or `esmfold2_fast`), write to another file and merge it
with any other entries; to report `ipsae_pae10_dist10`, add `ipsae_script` and its SHA256 to
`assets`. In the check, use `trex_esmfold2.adapter:full` (or `:fast`).

## esmfold2_design

- Target: one to three chains, full target sequence; no structure conditioning. Hotspots are
  optional and mapped to sequence positions. For repeated identical target chains, only the
  hotspots of the first copy that carries any are used; dropped hotspots are recorded.
  `execution.sequence_only_hotspots` in the campaign YAML names this anchor explicitly:
  `esmfold2_design` then receives exactly those hotspots, each of which must be a target hotspot.
- Binder: one exact length (25–250 residues) per launch (see [plugins](../../docs/plugins.md)).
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
`completed_<iiii>.json`.

## Licence

See the upstream licence of ESM and of each ESMFold2/ESM-C model. The upstream README states the
MIT licence for these models; check each model card before use.
