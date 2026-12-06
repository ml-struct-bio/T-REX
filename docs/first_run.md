# First run (CD45)

This run designs binders against CD45, one of the benchmark targets in the asset
bundle, with the default method pool (BindCraft2, RFD4-Proteina, PXDesign, ProteinMPNN
redesign and the canonical AF2 evaluation): one worker GPU (the minimum), a two-hour
allocation and Claude Code. It needs the [installation](../README.md#installation),
including the three plugins and the combined runtime file `$RUNTIME`, and a working
`claude auth status`. Two
hours on one GPU is a check of the installation.

The example folder [examples/publication_campaign](../examples/publication_campaign/README.md)
contains the campaign configuration and target descriptions. Step 1 adds the
CD45 structure from the asset bundle and the installation profile from your checkout.

| File | Content |
|---|---|
| `campaign.yaml` | Run shape, LLM profile, enabled methods and evaluation settings |
| `target.constraint.json` | Target ID `05_CD45`, chain `A`, hotspot `A1` |
| `target_residue_map.tsv` | Residue numbering of the 88-residue CD45 crop |
| `target.context.json` | Exact target sequence, its SHA256 and the SU-only objective |
| `common.template.json` | Canonical evaluation attempt cap and outage limit |
| `runtime_registry.json` | Execution contracts of the built-in Complexa modes and ProteinMPNN redesign |
| `plugin_contracts.json` | Execution contracts of BindCraft2, RFD4-Proteina and PXDesign |
| `installation.env.example` | Template for backend paths, the Claude Code path and `TMPDIR` |

**1. Copy the example outside the checkout and add the structure.** `trex prepare`
refuses a checkout with uncommitted changes, so keep your study files elsewhere.

```bash
STUDY_DIR="$(cd .. && pwd)/trex-studies/cd45"
ASSETS=/absolute/path/to/T-REX-assets
mkdir -p "$(dirname "$STUDY_DIR")"
cp -a examples/publication_campaign "$STUDY_DIR"
cp "$ASSETS/targets/bindcraft_targets/CD45.pdb" "$STUDY_DIR/CD45.pdb"
cp installation.env "$STUDY_DIR/installation.env"   # written by trex setup
```

Without `trex setup`, copy `$STUDY_DIR/installation.env.example` to
`$STUDY_DIR/installation.env` instead of the last command and set each path to your
installation.

The bundled CD45 structure has SHA256
`ea9e068e7f44d29d51e05e639bb361015350e26b4efdf45a67f8fc62c624efaa`; the residue map
and context in the example match exactly this file.

**2. Fill in the paths.**

- `campaign.yaml`: set `run.archive_root` to an absolute directory for runs, for
  example the folder `trex-runs` next to the checkout, written out in full.
- `installation.env`: `trex setup` wrote the backend paths. For Claude, add
  `TREX_CLAUDE_BINARY=` followed by the output of `command -v claude`, and
  for either provider set `TMPDIR=/tmp` or another directory of at most 73 characters, as in
  `installation.env.example`. If your compute nodes reach the Claude service only
  through an environment module (for example a site HTTPS proxy module), also set
  `TREX_CLAUDE_PROXY_MODULE` to that module; `launch.sbatch` loads it before the
  controller starts ([Claude Code CLI](claude-cli.md)). Add the three
  `TREX_BINDCRAFT2_*` paths ([BindCraft2](../plugins/trex-bindcraft2/DETAILS.md#configuration)).

Nothing else needs to change for this run.

**3. Check the inputs and prepare the run.** Run from the checkout with the
controller environment active. `--runs-root` must equal `run.archive_root`. Set the first
three lines to your Slurm account (see `sacctmgr show assoc user=$USER format=account`), GPU
partition and GPU type.

```bash
ACCOUNT=YOUR_SLURM_ACCOUNT
PARTITION=YOUR_GPU_PARTITION
GPU_TYPE=h100
RUNS_ROOT=/absolute/path/to/trex-runs   # the value of run.archive_root
RUN_ID=cd45-first-run-$(date +%Y%m%d-%H%M%S)   # a new folder on every attempt
RUN_DIR="$RUNS_ROOT/$RUN_ID"
# Runtime registry: built-in and plugin contracts plus the runtime file $RUNTIME
jq -s --arg path "$RUNTIME" --arg sha "$(sha256sum "$RUNTIME" | cut -d' ' -f1)" \
  '.[0] * .[1] | del(.notes) | .methods_runtime = {path: $path, sha256: $sha}' \
  "$STUDY_DIR/runtime_registry.json" "$STUDY_DIR/plugin_contracts.json" \
  > "$STUDY_DIR/runtime_registry.full.json"
trex campaign profile --config "$STUDY_DIR/campaign.yaml"
trex prepare --config "$STUDY_DIR/campaign.yaml" \
  --runtime-registry "$STUDY_DIR/runtime_registry.full.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --runs-root "$RUNS_ROOT" --run-id "$RUN_ID" \
  --require-method bindcraft2 --require-method rfd4_proteina --require-method pxdesign \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account "$ACCOUNT" --partition "$PARTITION" --gpu-type "$GPU_TYPE"
```

`trex campaign profile` prints the target identity. `trex prepare` writes and checks the
run directory and prints `"status": "prepared"`; if it fails, fix the cause and use a new
`RUN_ID` ([details](running.md#trex-prepare)). Each `--require-method` makes prepare fail
unless that plugin method is selected. `launch.sbatch` always requests
`--gres=gpu:<type>:<count>`; set `GPU_TYPE` to your cluster's GPU type name. `--provider-max-attempts` caps the number of LLM calls.

**4. Launch.**

```bash
sbatch "$RUN_DIR/launch.sbatch"
```

The job requests the worker GPUs (plus the serving GPU for Qwen) on one node for
`run.max_wall_hours`.

**5. Watch it** with `trex status "$RUN_DIR"` and `trex report "$RUN_DIR"`
([monitor](running.md#monitor-and-stop)). **6. After the job ends**, compute the final count
on CPU ([results](../README.md#checking-results)):

```bash
trex readout --run "$RUN_DIR"
python -m json.tool "$RUN_DIR/final_su.json" | head -40
```

## Scaling up

With four allocated GPUs, Claude can use all four as workers. For
local Qwen use workers `['0', '1', '2']`, serving GPU `'3'` and
`run.charged_worker_gpus: 3`, as in [the Qwen fields](../examples/publication_campaign/qwen.fields.yaml).
Set `run.max_wall_hours` to the desired duration in hours and request at least one
CPU per worker with `--cpus-per-task`. The built-in Complexa search modes
(`complexa_beam`, `complexa_best_of_n`, `complexa_fk_steering`, `complexa_mcts`) are
outside the default pool; add them to `run.enabled_families` to use them, after downloading their checkpoints
([assets](assets.md)). Their contracts are already in `runtime_registry.json`.
