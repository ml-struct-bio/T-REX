# CD45 campaign example

This folder is a complete, ready-to-copy campaign for CD45, one of the benchmark
targets in the T-REX asset bundle. The step-by-step instructions are in the main
README: [minimal first run](../../README.md#minimal-first-run-cd45).

| File | Content | Edit? |
|---|---|---|
| `campaign.yaml` | Campaign definition: 1 worker GPU, 2 h, Claude Opus 5 (`opus5_32k_medium`), Complexa beam search, ProteinMPNN redesign and canonical AF2 | Set `run.archive_root` |
| `target.constraint.json` | Target ID `05_CD45`, chain `A`, hotspot `A1` (as in `config/targets/cd45.json`) | No |
| `target_residue_map.tsv` | One row per residue of the 88-residue crop: chain, PDB residue number, amino acid, reference position | No |
| `target.context.json` | Exact sequence of chain A, its SHA256, `residue_start: 1`, the SU-only objective and one background claim | No |
| `common.template.json` | Canonical evaluation attempt cap (180 s) and evaluator outage limit (2 consecutive failures) | No |
| `runtime_registry.json` | Execution contracts of the built-in generators (`trex prepare --runtime-registry`) | Only to add methods |
| `installation.env.example` | Backend, Foldseek, MMseqs2 and Claude paths (`trex prepare --installation-profile`) | Copy and fill in (`trex setup` writes the backend paths to `installation.env` in the checkout) |
| `qwen.fields.yaml` | Fields to switch to a local Qwen model | Optional |
| `simple_controller.fields.yaml` | The full method pool (`run.enabled_families`: the eight de novo generators, ProteinMPNN redesign and canonical AF2) and `execution.bindcraft2_settings_mode` | For full-pool runs |
| `plugin_contracts.json` | Execution contracts for BindCraft2, RFD4-Proteina, PXDesign and ESMFold2-design | For full-pool runs |
| `target_goals.fields.yaml` | Example of optional secondary goals and tools | Optional |
| `target_panel.fields.json`, [target_panel.md](target_panel.md) | Optional same-binder comparison across target states | Optional |

The structure itself is not in the repository: copy
`T-REX-assets/targets/bindcraft_targets/CD45.pdb` next to `campaign.yaml`. The CD45
crop is numbered 1–88 with no insertion codes, so the residue map uses those numbers
as reference positions and the context sets `residue_start: 1`. The context's
`sequence_sha256` is the SHA256 of the sequence bytes only (no header, no newline):

```bash
python -c 'import hashlib; print(hashlib.sha256("PGVEKFQLHD...".encode()).hexdigest())'
```

For another target, follow [configure a new target](../../docs/new_target.md).

## Change the run shape and the methods

- Standard layout: `run.worker_gpus: ['0', '1', '2', '3']`, `run.max_wall_hours: 12`.
- Other built-in Complexa modes: add `complexa_best_of_n`, `complexa_fk_steering` or
  `complexa_mcts` to `run.enabled_families`. Their contracts are already in
  `runtime_registry.json`.
- For all eight de novo generators, ProteinMPNN redesign and canonical AF2, follow
  [Prepare the full method pool](#prepare-the-full-method-pool).
- Sonnet instead of Opus: `llm.profile: sonnet55_32k_medium`.
- Local Qwen: merge the `run` fields of [qwen.fields.yaml](qwen.fields.yaml) into your
  `run` section and replace the whole `llm` section with its `llm` section. Replace the
  interpreter, weight and manifest paths and choose a free port. That file uses three
  workers plus one serving GPU (`charged_worker_gpus: 3`).

## Prepare the full method pool

In the copied study, merge the two settings from [simple_controller.fields.yaml](simple_controller.fields.yaml)
into `campaign.yaml`: replace `run.enabled_families` and set `execution.bindcraft2_settings_mode`.
Install the four plugin adapters in the controller environment and configure their native runtimes.
Supply the three `TREX_BINDCRAFT2_*` paths in the installation profile and set `METHODS_RUNTIME`
to the absolute path of the operator's native runtime JSON for RFD4-Proteina, PXDesign and ESMFold2-design.
PXDesign needs an MSA for every distinct target sequence. See [target MSAs](../../docs/new_target.md#target-msas-pxdesign-and-optional-predictors)
and the [runtime registry format](../../docs/running.md#runtime-registry). This RFD4 contract exposes vanilla sampling.

Build the full runtime registry in the study directory. The following commands use Bash and jq.

```bash
cd "$STUDY_DIR"
runtime_path=$(realpath -e "${METHODS_RUNTIME:?Set METHODS_RUNTIME to the native runtime JSON}")
runtime_sha=$(sha256sum "$runtime_path" | cut -d' ' -f1)
jq -s --arg path "$runtime_path" --arg sha "$runtime_sha" \
  '.[0] * .[1] | del(.notes) | .methods_runtime = {path: $path, sha256: $sha}' \
  runtime_registry.json plugin_contracts.json > runtime_registry.full.json

required=()
for family in $(python -c 'from trex.campaign_profiles import SIMPLE_CONTROLLER_FAMILIES as pool; print(*(f for f in pool if f != "structure_refilter"))'); do
  required+=(--require-method "$family")
done
```

Use the [standard prepare command](../../README.md#minimal-first-run-cd45) in the same shell,
passing `--runtime-registry "$STUDY_DIR/runtime_registry.full.json"` and `"${required[@]}"`.
These flags require all nine generators and redesigners to pass selection; canonical AF2 is
checked separately. In the new run, `prepare_report.json` records selection and
`activation.json` lists all ten under `launch.enabled_families`.
ProteinMPNN becomes actionable when a suitable parent is available.

## Optional goals and tools

The full guide is [goals and objectives](../../docs/goals.md).

The example is SU-only: `objectives.secondary_goals` in `target.context.json` is `[]`.
Secondary goals describe an additional endpoint in words. They guide the Planner and
Supervisor but never change strict success, SU or the GPU-hour objective, and a goal
stays unassessed until a measurement exists. A goal has `id` and `description`, and
optionally `criteria` (declared assay requirements) and `tools` (optional methods or
observations offered for it). List order sets priority:

```json
[
  {
    "id": "human_affinity",
    "description": "Improve binding affinity against the specified human target construct"
  }
]
```

Either edit `objectives.secondary_goals` in your copied `target.context.json`, or keep
the SU-only context and add a `variant` section to `campaign.yaml`; `trex prepare`
then writes the selected definition next to the YAML (which must be outside the
checkout):

```yaml
variant:
  selected: target_goals            # or su_only
  target_goals:
    secondary_goals: goals.json     # a goal-list file relative to the YAML, or an inline list
    # optimizers: [arcrefine, proton_pottsmpnn_redesign]
    # diagnostics: {enabled_groups: [ph_geometry, mouse_conservation]}
```

Optimizers (ArcRefine, Proton-PottsMPNN) and target diagnostics are never enabled by
a goal's wording; select them explicitly and give them their execution contracts and
target inputs ([optional optimizers](../../docs/goals.md#optional-optimizers)).
[target_goals.fields.yaml](target_goals.fields.yaml) shows the fields
for a pH-dependence goal with Proton-PottsMPNN and an ortholog-binding goal with an
ortholog AF2 observation; its values are illustrations, not recommendations.

Background `claims` in the context are shown to both LLMs. A claim with `goal_ids`
is shown only while one of those goals is active.

## Optional cross-model observations

The example runs no optional predictions (`execution.automatic_observation: null`).
With installed ESMFold2 and Protenix runtimes, a campaign can request one
ESMFold2-Fast and one Protenix-v2 prediction for a representative of each new SU
cluster. Add the protocols to `common.template.json` under `optional`:

```json
{
  "optional": {
    "observations": {
      "esmfold2_complex_prediction": {"kind": "complex_prediction", "lane": "optional",
                                      "config": {"attempt_cap_s": 1800, "sample_models": ["esmfold2_fast"]}},
      "protenix_complex_prediction": {"kind": "complex_prediction", "lane": "optional",
                                      "config": {"attempt_cap_s": 1800}}
    }
  }
}
```

Each protocol needs `config.attempt_cap_s`, the per-attempt cap in seconds; without it
prepare marks the protocol unavailable. The 1800-second value is an illustration: measure
a suitable cap on your hardware. `sample_models` must include the model that
`automatic_observation` names; the ESMFold2 protocol's default plan is `esmfold2_full` only.

The ESMFold2 protocol runs through the plugins: install `plugins/trex-esmfold2` and
`plugins/trex-esmfold2-r`, and add a `methods.esmfold2_r_multichain` entry to the
`methods_runtime` file named in the runtime registry
([ESMFold2-R](../../plugins/trex-esmfold2-r/README.md)). The Protenix protocol needs a
registry entry `observations.protenix_complex_prediction` whose
`execution_contract.predictor_runtime` describes the installed official Protenix, with the
fields listed in step 4 of [target_panel.md](target_panel.md). With `--certify`, each
protocol needs a qualification receipt (`{path, sha256}`) under `observations` instead
([runtime registry](../../docs/running.md#runtime-registry)).

Then set in `campaign.yaml`:

```yaml
execution:
  automatic_observation:
    profile: new_su_cross_model_checks
    max_gpu_fraction: 0.15            # required: share of allocated worker GPU-hours
    observations:
      - protocol_id: esmfold2_complex_prediction
        model: esmfold2_fast
        seed: 0
      - protocol_id: protenix_complex_prediction
        model: protenix-v2
        seed: 101
```

These predictions are advisory: they report their own confidence and pose diagnostics and
never earn strict or SU credit. One Protenix prediction keeps all five native poses
as one observation. The LLMs can also request configured observations explicitly.
