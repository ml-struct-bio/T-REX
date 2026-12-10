# First run (CD45)

This run designs binders against CD45, one of the benchmark targets in the asset
bundle, with the default method pool (BindCraft2, RFD4-Proteina, PXDesign, the four
Proteina-Complexa search modes, ProteinMPNN and SolubleMPNN redesign and the canonical AF2 evaluation): one worker GPU (the minimum), a two-hour
allocation and the local Qwen4 model on a second GPU. It needs the
[installation](../README.md#installation), including `trex setup --with-qwen4` (setup also
installs the BindCraft2, RFD4-Proteina and PXDesign plugins and writes `$RUNTIME`).
For Claude instead, see [Claude instead of Qwen4](../README.md#claude-instead-of-qwen4).
Two hours on one worker GPU is a check of the installation.

The example folder [examples/publication_campaign](../examples/publication_campaign/README.md)
contains the campaign configuration and target descriptions. Step 1 adds the
CD45 structure from the asset bundle and the installation profile from your checkout.

| File | Content |
|---|---|
| `campaign.qwen4.yaml` | The campaign used below: run shape, local Qwen4 on GPU 0, enabled methods and evaluation settings |
| `campaign.yaml` | The same campaign with Claude instead of Qwen4 |
| `target.constraint.json` | Target ID `05_CD45`, chain `A`, hotspot `A1` |
| `target_residue_map.tsv` | Residue numbering of the 88-residue CD45 crop |
| `target.context.json` | Exact target sequence, its SHA256 and the SU-only objective |
| `common.template.json` | Canonical evaluation attempt cap and outage limit |
| `runtime_registry.json` | Execution contracts of the built-in Complexa modes and the ProteinMPNN plugin families |
| `plugin_contracts.json` | Execution contracts of BindCraft2, RFD4-Proteina and PXDesign |
| `installation.env.example` | Template for backend paths, the Claude Code path and `TMPDIR` |

**1. Copy the example outside the checkout and add the structure.** `trex prepare`
refuses a checkout with uncommitted changes, so keep your study files elsewhere.

```bash
STUDY_DIR="$(cd .. && pwd)/trex-studies/cd45"
ASSETS="$(cd .. && pwd)/T-REX-assets"   # campaign.qwen4.yaml expects T-REX-home/{T-REX,T-REX-assets,trex-studies}
mkdir -p "$(dirname "$STUDY_DIR")"
cp -a examples/publication_campaign "$STUDY_DIR"
cp "$ASSETS/targets/bindcraft_targets/CD45.pdb" "$STUDY_DIR/CD45.pdb"
cp installation.env "$STUDY_DIR/installation.env"   # written by trex setup
```

Without `trex setup`, copy `$STUDY_DIR/installation.env.example` to
`$STUDY_DIR/installation.env` instead of the last command, set each path to your
installation and add the three `TREX_BINDCRAFT2_*` keys
([BindCraft2](../plugins/trex-bindcraft2/DETAILS.md#configuration)).

The bundled CD45 structure has SHA256
`ea9e068e7f44d29d51e05e639bb361015350e26b4efdf45a67f8fc62c624efaa`; the residue map
and context in the example match exactly this file.

**2. Fill in the paths.**

- `installation.env`: `trex setup` wrote the backend paths, the three `TREX_BINDCRAFT2_*`
  paths ([BindCraft2](../plugins/trex-bindcraft2/DETAILS.md#configuration)) and `TMPDIR=/tmp`
  (any directory of at most 73 characters works). For Claude, add
  `TREX_CLAUDE_BINARY=` followed by the output of `command -v claude`. If your compute nodes reach the Claude service only
  through an environment module (for example a site HTTPS proxy module), also set
  `TREX_CLAUDE_PROXY_MODULE` to that module; `launch.sbatch` loads it before the
  controller starts ([Claude Code CLI](claude-cli.md)).

Nothing else needs to change for this run.

**3. Check the inputs and prepare the run.** Run from the checkout with the
controller environment active. Each run gets a new directory `$STUDY_DIR/runs/cd45-first-run-<date>-<time>`. Set the first
three lines to your Slurm account (see `sacctmgr show assoc user=$USER format=account`), GPU
partition and GPU type, and the next two to the GPU count and hours (GPU 0 serves Qwen4, the others are
workers; GPU-h = workers × hours).

```bash
ACCOUNT=YOUR_SLURM_ACCOUNT
PARTITION=YOUR_GPU_PARTITION
GPU_TYPE=h100
GPUS=2               # Qwen4 on GPU 0 + 1 worker; GPUS=4: 3 workers
HOURS=2
CONFIG="$STUDY_DIR/campaign.qwen4.yaml"   # Claude: campaign.yaml (first see "Claude instead of Qwen4" in the README)
RUNTIME="$(cd .. && pwd)/methods_runtime.json"   # plugin runtime file written by trex setup
# Runtime registry: built-in and plugin contracts plus the runtime file $RUNTIME
jq -s --arg path "$RUNTIME" --arg sha "$(sha256sum "$RUNTIME" | cut -d' ' -f1)" \
  '.[0] * .[1] | del(.notes) | .methods_runtime = {path: $path, sha256: $sha}' \
  "$STUDY_DIR/runtime_registry.json" "$STUDY_DIR/plugin_contracts.json" \
  > "$STUDY_DIR/runtime_registry.full.json"
trex campaign profile --config "$CONFIG"
trex prepare --config "$CONFIG" \
  --runtime-registry "$STUDY_DIR/runtime_registry.full.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --require-method bindcraft2 --require-method rfd4_proteina --require-method pxdesign \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account "$ACCOUNT" --partition "$PARTITION" --gpu-type "$GPU_TYPE" \
  --gpus "$GPUS" --max-wall-h "$HOURS"
RUN_DIR="$(ls -td "$STUDY_DIR"/runs/*/ | head -1)"   # the run just prepared
```

`trex campaign profile` prints the target identity. `trex prepare` writes and checks the
run directory and prints `"status": "prepared"`; if it fails, fix the cause and run it
again ([details](running.md#trex-prepare)). Each `--require-method` makes prepare fail
unless that plugin method is selected. `launch.sbatch` always requests
`--gres=gpu:<type>:<count>`; set `GPU_TYPE` to your cluster's GPU type name. `--provider-max-attempts` caps the number of LLM calls.

**4. Launch.**

```bash
sbatch "$RUN_DIR/launch.sbatch"
```

The job requests `GPUS` GPUs (workers plus the Qwen serving GPU) on one node for
`HOURS` hours.

**5. Watch it** with `trex status "$RUN_DIR"` and `trex report "$RUN_DIR"`
([monitor](running.md#monitor-and-stop)). **6. After the job ends**, compute the final count
on CPU ([results](../README.md#checking-results)):

```bash
trex readout --run "$RUN_DIR"
python -m json.tool "$RUN_DIR/final_su.json" | head -40
```

## Scaling up

Set `GPUS=5` for four workers (GPU 0 serves Qwen4) and `HOURS` to the duration. With
Claude every GPU is a worker (`GPUS=4`: four workers). Request at least one CPU per
worker with `--cpus-per-task`.
