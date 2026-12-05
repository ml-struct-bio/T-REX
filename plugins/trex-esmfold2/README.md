# trex-esmfold2

T-REX method plugin for ESMFold2 ([Biohub/esm](https://github.com/Biohub/esm), pinned commit
`43b4548b86762edfa747b07d5f440aad3c33acee`). It registers three families through the
`trex.backends` entry points in `pyproject.toml`:

| Family | Entry point | Role |
|---|---|---|
| `esmfold2_design` | `trex_esmfold2.adapter:design` | Generator (optional, outside the default method pool): sequence-conditioned binder design with the upstream critic ensemble |
| `esmfold2_full` | `trex_esmfold2.adapter:full` | Refilter: Full ESMFold2 prediction of one existing parent complex |
| `esmfold2_fast` | `trex_esmfold2.adapter:fast` | Refilter: ESMFold2-Fast prediction of one existing parent complex |

All native scores are diagnostic; SU comes only from canonical AF2. To use a family, list it in
`run.enabled_families`, give it an execution contract in the runtime registry
([plugins](../../docs/plugins.md)) and a native runtime entry (step 4).

## Install

These steps install `esmfold2_design`; for `esmfold2_full` or `esmfold2_fast`, steps 3–5 change
slightly ([below](#install-esmfold2_full-or-esmfold2_fast)). Run steps 2–4 in one Bash shell on a
machine with internet access, with `uv` and `jq` on `PATH`; compute nodes need no internet.
Disk: about 6 GB for the environment and 149 GB for the `esmfold2_design` weights.

### 1. Adapter

From the T-REX checkout, with the controller environment active:

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-esmfold2
```

### 2. Native environment

ESMFold2 runs in its own Python 3.12 environment, built from a clean checkout at the pinned
commit. Choose an absolute directory that the compute nodes can read:

```bash
export ESM_ROOT=/absolute/path/to/esmfold2
git clone https://github.com/Biohub/esm.git "$ESM_ROOT/esm"
git -C "$ESM_ROOT/esm" checkout 43b4548b86762edfa747b07d5f440aad3c33acee
uv venv --python 3.12 "$ESM_ROOT/env"
uv pip install --python "$ESM_ROOT/env/bin/python" -e "$ESM_ROOT/esm" modal
```

This is the upstream `pip install esm`, from the checkout, with the dependencies in its
`pyproject.toml` (including `torch` 2.11 with CUDA 13). `esmfold2_design` runs the upstream
`cookbook/tutorials/binder_design.py`, which imports `modal`; the script's other dependency,
`abnumber`, is used only for antibody binders and is not needed. Do not modify tracked files in the checkout: T-REX
rejects another commit or a modified checkout.

### 3. Weights

T-REX does not redistribute weights. Download them from the official
[biohub](https://huggingface.co/biohub) Hugging Face repositories at the commits below into an
offline cache. A download by commit does not write `refs/main`, which must equal the pinned
commit, so `fetch` writes it. `HF_HOME` keeps the Hugging Face download cache out of your home
directory.

```bash
export HF_HOME=$ESM_ROOT/hf-home
export HF_HUB_CACHE=$ESM_ROOT/hf-cache
fetch() {  # fetch <model> <40-character commit>
  "$ESM_ROOT/env/bin/python" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2], cache_dir=sys.argv[3])' "biohub/$1" "$2" "$HF_HUB_CACHE"
  mkdir -p "$HF_HUB_CACHE/models--biohub--$1/refs"
  printf %s "$2" > "$HF_HUB_CACHE/models--biohub--$1/refs/main"
}

cat > "$ESM_ROOT/esmfold2_design.models" <<'EOF'
ESMC-6B                                       af1602ba7406f521b11bf8f81d52af378cde09e4
ESMFold2-Experimental-Fast                    ef1fbacdd089429397f09a2b7d9799197bc901f8
ESMFold2-Experimental-Fast-Cutoff2025         13f892d3bc9de27aa475e8a12ec76dba4054f4a2
ESMFold2-Experimental                         61717221f7546753c1fdd5366ae507fe3a40d10f
ESMFold2-Experimental-Cutoff2025              9a7c65fc1fae998c39f448f9b4fd4c0e00b2325f
ESMFold2-Experimental-Fast-base300M-step250k  de96695b33d6bafd4497cec08437a612ff96b7b9
ESMFold2-Experimental-Fast-base300M-step500k  b3d26b993570dc726b7ed8e96e4836bbea48c3d9
ESMFold2-Experimental-Fast-base300M-step750k  6bd19f397a3f43ddf059cf4bfd26c1cc29160b88
ESMFold2-Experimental-Fast-base300M-step1000k 09355a5491ea277b7720679eef545be16b742ff8
ESMFold2-Experimental-Fast-base300M-step1500k 21531e59002c9205284715e28ee802dafb430637
ESMFold2-Experimental-Fast-base600M-step250k  03e2a891459fba839b30854bc7c7cba3a187b311
ESMFold2-Experimental-Fast-base600M-step500k  442da4f3c01ff698b0f10b91a29b3b0493ec899b
ESMFold2-Experimental-Fast-base600M-step750k  51b3b03e0d8f8dd6f53bbc1c65048a7faaf9f200
ESMFold2-Experimental-Fast-base600M-step1000k 5ab6fedc83c286f4448344734a6edf9f56a999ed
ESMFold2-Experimental-Fast-base600M-step1500k 15cf2d6648692f6c17cee1297d8a285476fffa9b
ESMFold2-Experimental-Fast-base6B-step250k    7e61b1244d8445639f488ceb884393c122a668f0
ESMFold2-Experimental-Fast-base6B-step500k    6a311b01b2e2938f32b70f224265501f29be9bd3
ESMFold2-Experimental-Fast-base6B-step750k    9e0a02e92f5146dca6a904b4d60985f5c0b83728
ESMFold2-Experimental-Fast-base6B-step1000k   de6eeaf520ec9f354f971b5d430ead6c9ef9df67
ESMFold2-Experimental-Fast-base6B-step1500k   a69403ad7214ed9f2ae30d4d43b098eaa0ab3c82
ESMC-300M-250000                              94746e96b19e0dda28e8c1a6ba8fd0b606c77f8d
ESMC-300M-500000                              94d4d5e5fadc8d1ec9d6403ef49ab4fd91689bd9
ESMC-300M-750000                              95d416ca3152ce391da2a3d2a1e95c32a455df5a
ESMC-300M-1000000                             1c9f429f631457eea4820bca2ea39590b871e6e8
ESMC-300M-1500000                             f17ac336174c16fae2fccebaffc86f47025c3c55
ESMC-600M-250000                              4adbe455fd8f75992a7ff0645f7e4af1900784d2
ESMC-600M-500000                              0ea57fbc8983c535ceacc877a32479bbadd5582c
ESMC-600M-750000                              c3d664506ffdf29f98b3e61f7d829a8392bfc5af
ESMC-600M-1000000                             67a2cfcfd28528bc9da512d49a4d0215c1aa67c6
ESMC-600M-1500000                             f45f700af21f5a88bae2a1e58547ac0b002c362b
ESMC-6B-250000                                924070dccc56749e9d4240d1ce87a3fb7084447a
ESMC-6B-500000                                ebbac88af6f982cfb8ab2d6aa111375961085e3f
ESMC-6B-750000                                4e6341ac7a33a6a0311cd0b2409e554b39aa85e2
ESMC-6B-1000000                               7146a46ae41facf145f85bb1715904ddd16f798a
EOF
while read -r name commit; do fetch "$name" "$commit"; done < "$ESM_ROOT/esmfold2_design.models"

curl -L -o "$ESM_ROOT/ccd.pkl" https://huggingface.co/biohub/ESMFold2/resolve/69869f737beffec5294845ede23db5fc0b4f509e/ccd.pkl
echo "9ff44b1927c6b9198e38ffe0928706827a09a350c15530beeeabebfa88038fc5  $ESM_ROOT/ccd.pkl" | sha256sum -c -
```

The list holds `ESMC-6B`, the four hero and fifteen scaling critics (the required set in
`src/trex_esmfold2/constants.py`), then the fourteen ESM-C backbones that the scaling critics
load at run time (`esmc_id` in each critic's `config.json`; `base6B-step1500k` uses `ESMC-6B`).
Keep the backbone names as written: the critics use these IDs, Hugging Face redirects them to the
renamed repositories (`ESMC-300M-step250k` and so on), and the cache folders must use the IDs
the critics name. `ccd.pkl` is the CCD dictionary from `biohub/ESMFold2`.

### 4. Runtime entry

The native runtime is a JSON file `{"methods": {"<family>": {...}}}` that the runtime registry
references. In the same shell, this writes the `esmfold2_design` entry: `models` comes from the
list above, and `assets` holds the SHA256 of every snapshot file and of `ccd.pkl` (preflight
rejects a snapshot file that is not in `assets`):

```bash
FAMILY=esmfold2_design
{
  while read -r name commit; do
    find -L "$HF_HUB_CACHE/models--biohub--$name/snapshots/$commit" -type f
  done < "$ESM_ROOT/$FAMILY.models"
  echo "$ESM_ROOT/ccd.pkl"
} | xargs -d '\n' sha256sum > "$ESM_ROOT/$FAMILY.sha256"
jq -n --arg family "$FAMILY" --arg root "$ESM_ROOT" --arg cache "$HF_HUB_CACHE" \
  --rawfile models "$ESM_ROOT/$FAMILY.models" --rawfile sums "$ESM_ROOT/$FAMILY.sha256" '
  {methods: {($family): {
    repo: "\($root)/esm",
    python: "\($root)/env/bin/python",
    hf_hub_cache: $cache,
    ccd_path: "\($root)/ccd.pkl",
    models: ($models | split("\n") | map(select(length > 0) | split(" +"; null)
             | {key: "biohub/\(.[0])", value: .[1]}) | from_entries),
    assets: ($sums | split("\n") | map(select(length > 0) | {key: .[66:], value: .[0:64]})
             | from_entries)}}}' > "$ESM_ROOT/methods_runtime.json"
```

The result has 34 `models` and 228 `assets`; shortened:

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

### 5. Check

With the controller environment active:

```bash
export TREX_METHODS_RUNTIME=$ESM_ROOT/methods_runtime.json
trex-backend list | grep esmfold2
TREX_DISABLE_ENTRYPOINT_BACKENDS=1 TREX_BACKEND_PLUGINS=trex_esmfold2.adapter:design \
  trex-backend validate
```

Expected output (validation reads every asset and takes a few minutes):

```text
esmfold2_design	extension	generator	available	2 parameters
esmfold2_fast	extension	refilter	available	2 parameters
esmfold2_full	extension	refilter	available	2 parameters
OK	esmfold2_design	Pinned source and checkpoint hashes verified; certification not requested
Validated 1 backend extension(s).
```

The two variables limit `trex-backend validate` to `esmfold2_design`. Without them it checks
every installed plugin family and stops at the first failure, for example
`FAIL esmfold2_fast KeyError: 'esmfold2_fast'` when the runtime file has no entry for that family.
`trex-methods check esmfold2_design` runs the same single-family check.

### Enable in a campaign

Add `esmfold2_design` to `run.enabled_families` and its execution contract to the runtime
registry. Each design reloads the 15 scaling critics and their ESM-C backbones (about 155 GB);
give the job enough memory to keep them in the page cache (`trex prepare --mem-gb`): the critic
stage took about 1 min per design with 400 GB and 2–8 min with 128 GB.

```bash
cd "$STUDY_DIR"
cat > esmfold2_design.contract.json <<'EOF'
{"methods": {"esmfold2_design": {"execution_contract": {
  "control_support": {"change_running_sample_count": false, "checkpoint_resume": false,
                      "extend_current_process_lease": true, "stop": true},
  "length_domain": {"minimum": 50, "maximum": 120},
  "native_parameters": {
    "num_designs": {"type": "integer", "minimum": 1, "maximum": 4},
    "optimization_steps": {"enum": [75, 150, 225]},
    "binder_length": {"type": "integer", "minimum": 50, "maximum": 120, "required": true}},
  "output_bound_semantics": {"kind": "qualified_exact_parameter_bound",
                             "parameter": "num_designs", "default": 1}}}}}
EOF
# Add the contract to the registry you prepare with (it must reference methods_runtime)
jq -s '.[0] * .[1]' runtime_registry.full.json esmfold2_design.contract.json \
  > runtime_registry.esmfold2.json
```

Pass `--runtime-registry "$STUDY_DIR/runtime_registry.esmfold2.json"` to `trex prepare`.

### Install esmfold2_full or esmfold2_fast

Steps 1 and 2 are the same. In step 3, use a model list with `ESMC-6B` and the folding model in
place of `esmfold2_design.models`:

```bash
printf '%s\n' 'ESMC-6B af1602ba7406f521b11bf8f81d52af378cde09e4' \
  'ESMFold2 69869f737beffec5294845ede23db5fc0b4f509e' > "$ESM_ROOT/esmfold2_full.models"
printf '%s\n' 'ESMC-6B af1602ba7406f521b11bf8f81d52af378cde09e4' \
  'ESMFold2-Fast 45fe8656f5b3ef493c17fcf9abe9a2968902e712' > "$ESM_ROOT/esmfold2_fast.models"
while read -r name commit; do fetch "$name" "$commit"; done < "$ESM_ROOT/esmfold2_full.models"   # or esmfold2_fast.models
```

In step 4, set `FAMILY=esmfold2_full` (or `esmfold2_fast`), write to another file and merge it
with any other entries; to report `ipsae_pae10_dist10`, add `ipsae_script` and its SHA256 to
`assets`. In step 5, use `trex_esmfold2.adapter:full` (or `:fast`).

## esmfold2_design

- Target: one to three chains, full target sequence; no structure conditioning. Hotspots are
  optional and mapped to sequence positions. For repeated identical target chains, only the
  hotspots of the first copy that carries any are used; dropped hotspots are recorded.
  `execution.sequence_only_hotspots` in the campaign YAML names this anchor explicitly:
  `esmfold2_design` then receives exactly those hotspots, each of which must be a target hotspot.
- Binder: one exact length (25–250 residues) per launch (see [plugins](../../docs/plugins.md)).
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
`completed_<iiii>.json`.

## Licence

See the upstream licence of ESM and of each ESMFold2/ESM-C model. The upstream README states the
MIT licence for these models; check each model card before use.
