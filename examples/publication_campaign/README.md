# CD45 campaign example

This folder is a complete, ready-to-copy campaign for CD45, one of the benchmark
targets in the T-REX asset bundle. The step-by-step instructions are in the
[first run](../../docs/first_run.md) guide.

| File | Content | Edit? |
|---|---|---|
| `campaign.yaml` | Campaign definition: 1 worker GPU, 2 h, Claude Opus 5 (`opus5_32k_medium`) and the default method pool (BindCraft2, RFD4-Proteina, PXDesign, the four Complexa search modes, ProteinMPNN and SolubleMPNN redesign, canonical AF2) | Runs go to `runs/` in this folder |
| `target.constraint.json` | Target ID `05_CD45`, chain `A`, hotspot `A1` (as in `config/targets/cd45.json`) | No |
| `target_residue_map.tsv` | One row per residue of the 88-residue crop: chain, PDB residue number, amino acid, reference position | No |
| `target.context.json` | Exact sequence of chain A, its SHA256, `residue_start: 1`, the SU-only objective and one background claim | No |
| `common.template.json` | Canonical evaluation attempt cap (180 s) and evaluator outage limit (2 consecutive failures) | No |
| `runtime_registry.json` | Execution contracts of the Complexa modes and ProteinMPNN/SolubleMPNN redesign | No; combined with the plugin contracts ([below](#runtime-registry-for-the-plugins)) |
| `installation.env.example` | Backend, Foldseek, MMseqs2 and Claude paths (`trex prepare --installation-profile`) | Copy and fill in (`trex setup` writes the backend paths to `installation.env` in the checkout) |
| `campaign.qwen4.yaml` | The same campaign with the local Qwen4 model (`qwen4_32k_nothink`) on GPU 0; the README default | Runs go to `runs/` in this folder |
| `qwen.fields.yaml` | Fields to switch to the local Qwen3.6 model | Optional |
| `qwen4.fields.yaml` | Fields to switch another campaign to the local Qwen4 model | Optional |
| `plugin_contracts.json` | Execution contracts for BindCraft2, RFD4-Proteina and PXDesign | No |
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

- Standard layout: `trex prepare --gpus 5 --max-wall-h 12` (Qwen4: GPU 0 serves, 4 workers;
  Claude: `--gpus 4`).
- Sonnet instead of Opus: `llm.profile: sonnet55_32k_medium`.
- Local Qwen3.6: merge the `run` fields of [qwen.fields.yaml](qwen.fields.yaml) into your
  `run` section and replace the whole `llm` section with its `llm` section. Replace the
  interpreter, weight and manifest paths and choose a free port. That file uses three
  workers plus one serving GPU (`charged_worker_gpus: 3`).

## Runtime registry for the plugins

The default method pool in `campaign.yaml` (BindCraft2, RFD4-Proteina, PXDesign, the
four built-in Complexa search modes, ProteinMPNN and SolubleMPNN redesign and canonical AF2) needs the
BindCraft2, RFD4-Proteina, PXDesign and ProteinMPNN plugins (all installed by `trex setup`), the three
`TREX_BINDCRAFT2_*` paths in the installation profile and a runtime registry that adds
[plugin_contracts.json](plugin_contracts.json) and your native runtime file (the
RFD4-Proteina and PXDesign entries) to `runtime_registry.json`. The
[Quick Start](../../README.md#quick-start) builds it as `runtime_registry.full.json`
with one `jq` command. PXDesign needs an MSA for every distinct target sequence
([target MSAs](../../docs/new_target.md#target-msas-pxdesign-and-optional-predictors));
see also the [runtime registry format](../../docs/running.md#runtime-registry). This RFD4
contract exposes vanilla sampling.

With `--require-method` for each plugin family, prepare fails unless that method is
selected. In the new run, `prepare_report.json` records selection and `activation.json`
lists the methods under `launch.enabled_families`. ProteinMPNN and SolubleMPNN become actionable
when a suitable parent is available.

## Optional goals and tools

The example is SU-only. To add secondary goals, see [goals and objectives](../../docs/goals.md);
[target_goals.fields.yaml](target_goals.fields.yaml) shows example fields.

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
