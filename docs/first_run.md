# First run (CD45)

This run designs binders against CD45, one of the benchmark targets in the asset
bundle, with a small setup: one worker GPU (the minimum), a two-hour allocation,
Claude Code, and only built-in methods (Proteina-Complexa beam search,
ProteinMPNN redesign and the canonical AF2 evaluation). It needs the
[installation](../README.md#installation) and a working `claude auth status`. Two
hours on one GPU is an end-to-end check of the installation, not a benchmark.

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
| `installation.env.example` | Template for backend paths, the Claude Code path and `TMPDIR` |

**1. Copy the example outside the checkout and add the structure.** `trex prepare`
refuses a checkout with uncommitted changes, so keep your study files elsewhere.

```bash
STUDY_DIR="$HOME/trex-studies/cd45"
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
  example `$HOME/trex-runs` written out in full.
- `installation.env`: `trex setup` wrote the backend paths. For Claude, add
  `TREX_CLAUDE_BINARY=` followed by the output of `command -v claude`, and
  for either provider set `TMPDIR=/tmp` or another directory of at most 73 characters, as in
  `installation.env.example`. If your compute nodes reach the Claude service only
  through an environment module (for example a site HTTPS proxy module), also set
  `TREX_CLAUDE_PROXY_MODULE` to that module; `launch.sbatch` loads it before the
  controller starts ([Claude Code CLI](claude-cli.md)).

Nothing else needs to change for this run.

**3. Check the inputs and prepare the run.** Run from the checkout with the
controller environment active. `--runs-root` must equal `run.archive_root`.

```bash
RUNS_ROOT=/absolute/path/to/trex-runs   # the value of run.archive_root
RUN_ID=cd45-first-run
RUN_DIR="$RUNS_ROOT/$RUN_ID"
trex campaign profile --config "$STUDY_DIR/campaign.yaml"
trex prepare --config "$STUDY_DIR/campaign.yaml" \
  --runtime-registry "$STUDY_DIR/runtime_registry.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --runs-root "$RUNS_ROOT" --run-id "$RUN_ID" \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account YOUR_SLURM_ACCOUNT --partition YOUR_GPU_PARTITION --gpu-type h100
```

`trex campaign profile` prints the target identity (target ID, structure and
context hashes). It writes nothing for a YAML without a `variant` section. With
one that derives a definition (`target_goals`, or `su_only` while the YAML enables
a goal optimizer), it writes the derived definition files next to the YAML, as
`trex prepare` does (see [goals](goals.md)). `trex prepare` copies the checkout into
`$RUN_DIR/source`, checks the target files and method contracts, records the
executables it will use, writes the run directory and verifies it with the copied
code. It prints `"status": "prepared"` and exits 0 when the run directory is
complete. If a check fails before the run directory exists (for example a missing
file, uncommitted changes in the checkout, or `--runs-root` different from
`run.archive_root`), prepare prints the reason and creates nothing; a later failure
writes the reasons to `$RUN_DIR/prepare_report.json`. Prepare never reuses a run
directory: after a failure, fix the cause and prepare again with a new `RUN_ID`, or
delete the failed run directory first. Backend and model availability are checked
when the job starts. Prepare records the exact Claude Code executable; if it changes
or is removed before the job starts, the job stops at launch and you prepare a new
run. `launch.sbatch` always requests `--gres=gpu:<type>:<count>`; set `--gpu-type` to
your cluster's GPU type name. `--provider-max-attempts` caps the number of LLM calls.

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
CPU per worker with `--cpus-per-task`. Add the other built-in Complexa search modes
(`complexa_best_of_n`, `complexa_fk_steering`, `complexa_mcts`) to
`run.enabled_families`; their contracts are already in `runtime_registry.json`.
For all nine generation and redesign methods plus canonical AF2, use the
[full method pool setup](../examples/publication_campaign/README.md#prepare-the-full-method-pool).
It includes the four plugin execution contracts and checks that every requested method was selected.
