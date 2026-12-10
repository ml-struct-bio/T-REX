# trex-esmfold2

T-REX method plugin for ESMFold2 ([Biohub/esm](https://github.com/Biohub/esm), pinned commit
`43b4548b86762edfa747b07d5f440aad3c33acee`). It registers three families, all optional and
outside the default method pool:

| Family | Entry point | Role |
|---|---|---|
| `esmfold2_design` | `trex_esmfold2.adapter:design` | Generator: sequence-conditioned binder design with the upstream critic ensemble |
| `esmfold2_full` | `trex_esmfold2.adapter:full` | Refilter: Full ESMFold2 prediction of one existing parent complex |
| `esmfold2_fast` | `trex_esmfold2.adapter:fast` | Refilter: ESMFold2-Fast prediction of one existing parent complex |

All native scores are diagnostic; SU comes only from canonical AF2. The setup below installs
`esmfold2_design`; for `esmfold2_full` or `esmfold2_fast` see
[details](DETAILS.md#install-esmfold2_full-or-esmfold2_fast).

## Setup

Run in one Bash shell from the T-REX checkout with the controller environment active, on a
host with internet access (no GPU needed). About 155 GB of disk (149 GB of weights).
`ESM_ROOT` is any absolute folder the compute nodes can read.

```bash
# 1. Adapter, in the T-REX controller environment
uv pip install --python "$(command -v python)" -e plugins/trex-esmfold2

# 2. ESMFold2 at the pinned commit, in its own Python 3.12 environment
export ESM_ROOT=/absolute/path/to/esmfold2
git clone https://github.com/Biohub/esm.git "$ESM_ROOT/esm"
git -C "$ESM_ROOT/esm" checkout 43b4548b86762edfa747b07d5f440aad3c33acee
uv venv --python 3.12 "$ESM_ROOT/env"
uv pip install --python "$ESM_ROOT/env/bin/python" -e "$ESM_ROOT/esm" modal

# 3. Weights at pinned Hugging Face commits, in an offline cache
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

# 4. Runtime entry: $ESM_ROOT/methods_runtime.json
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

Installation notes and the runtime entry fields: [details](DETAILS.md#installation-notes).

## Check

In the same shell (validation reads every asset and takes a few minutes):

```bash
TREX_METHODS_RUNTIME="$ESM_ROOT/methods_runtime.json" \
TREX_DISABLE_ENTRYPOINT_BACKENDS=1 TREX_BACKEND_PLUGINS=trex_esmfold2.adapter:design \
  trex-backend validate
```

Expected output:

```text
OK	esmfold2_design	Pinned source and checkpoint hashes verified; certification not requested
Validated 1 backend extension(s).
```

## Enable in a campaign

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
# Merge the ESMFold2 runtime entry into the default-pool runtime file ($RUNTIME), then
# add the contract and the merged runtime file to the registry you prepare with
jq -s '.[0] * .[1]' "$RUNTIME" "$ESM_ROOT/methods_runtime.json" > methods_runtime.esmfold2.json
jq -s --arg p "$PWD/methods_runtime.esmfold2.json" \
  --arg s "$(sha256sum methods_runtime.esmfold2.json | cut -d' ' -f1)" \
  '.[0] * .[1] | .methods_runtime = {path: $p, sha256: $s}' \
  runtime_registry.full.json esmfold2_design.contract.json > runtime_registry.esmfold2.json
```

Pass `--runtime-registry "$STUDY_DIR/runtime_registry.esmfold2.json"` and
`--require-method esmfold2_design` to `trex prepare`.

## Action parameters

| Family | Parameter | Values (default) |
|---|---|---|
| `esmfold2_design` | `num_designs` | 1–4 (1) |
| `esmfold2_design` | `optimization_steps` | 75, 150, 225 (150) |
| `esmfold2_design` | `binder_length` | one exact length per launch; 50–120 in the contract above |
| `esmfold2_full`, `esmfold2_fast` | `critic_usage` | `evaluation_only` (default), `outer_loop_selection` |

More: [details](DETAILS.md) (inputs, outputs, the refilters). See the upstream licence of ESM
and of each ESMFold2/ESM-C model; the upstream README states the MIT licence for these models.
