# Reproducibility

## Identify a run

Keep the complete run directory and the structures its records reference. A run
records its own frozen source (`source/`, `source_manifest.json`), resolved
configuration (`run_manifest.json`, `controller_config.json`), bound executables
(`runtime_executables.json`) and `archive/run_provenance.json`, which records
backend revisions, model and input identities, software versions and effective
settings. Matching checkpoints and seeds alone do not reproduce a campaign: LLM
sampling and asynchronous execution make runs differ.

The LLM prompt catalog of the default campaign profile, rendered without a campaign
context, is [trex/data/docs/all_prompts_snapshot.txt](../trex/data/docs/all_prompts_snapshot.txt).
To view the catalog, print it from the checkout:

```bash
python scripts/all_prompts.py | less
```

Contributors regenerate the snapshot as described in
[CONTRIBUTING](../CONTRIBUTING.md#prompt-snapshots).

The prompts a run actually sent are saved in its archive (`llm_inputs/`, referenced
by hash from `llm_call_records.jsonl`).

## Software versions

The installation profiles pin compatible dependencies for separate environments:
[serving_environment.json](../config/reproducibility/serving_environment.json),
[complexa_environment.json](../config/reproducibility/complexa_environment.json)
and the lock files in `config/trex/`. Backend
source revisions installed by
`trex setup` are in [production_stack.json](../config/reproducibility/production_stack.json);
the patched backend overlays and their base commits are in
[runtime_overlays.json](../config/reproducibility/runtime_overlays.json).
`trex-validate --target <target> --enabled-families ... --require-backends
--verify-backend-revisions` ([check the installation](installation.md#check-the-installation))
checks the installed backend revisions against the reviewed pins; `trex prepare`,
`trex campaign preflight` and `trex design` (except `--dry-run`) always run the same check.

## Configuration and output semantics

Output binder and target chain roles are verified before clustering, export and
panel selection; results with unresolved roles are excluded.

To rescore a design of the CD45 example with the standalone AF2 rescore
(`python -m trex.af2_refilter_runner`, default `--protocol af2_refold`), pass these
options with the design's target and binder chains:

| Option | Where the value comes from | Default |
|---|---|---|
| `--observation-profile` | `canonical_af2_structural` (the profile of the example's `structural_campaign`) | `canonical_af2_binder_aligned` |
| `--seed` | `execution_input.seed` in the evaluation's `af2_refilter_result.json` | `0` |
| `--model-names` | `scoring_protocol.model_names` in the same file | `model_1_multimer_v3` |

A campaign with `execution.strict_thresholds` also passes `--evaluation-policy` (the
`af2_evaluation_policy.json` written beside each evaluation). Under that profile a Complexa design
is judged by Complexa's own AF2 check during generation and has no `af2_refilter_result.json`; its row
records the model (`af2_model_name`), run with 3 recycles and the initial guess.

Run the rescore on a GPU node with the Complexa interpreter (`TREX_COMPLEXA_PYTHON`),
which has JAX and ColabDesign; the controller environment has neither. Put the
checkout on `PYTHONPATH`, as campaigns do:

```bash
PYTHONPATH=/absolute/path/to/T-REX "$TREX_COMPLEXA_PYTHON" -m trex.af2_refilter_runner \
  --input-pdb design.pdb --out-dir rescore
```

`trex-analyze summary` reports the latest online evidence. A best-N export or a
panel is not the campaign result; the final SU is `final_su.json` from
`trex readout --run "$RUN_DIR"`. Check its `status` before reporting a count. See
[outputs and analysis](outputs-and-analysis.md).

## AF2 model choice

Under the default profile, each canonical evaluation uses an AF2 seed and one of the five
AlphaFold-Multimer models (`model_1_multimer_v3` to `model_5_multimer_v3`), both derived
from its evaluation ID and the campaign seed ([`trex/backends/af2.py`](../trex/backends/af2.py),
[`trex/af2_models.py`](../trex/af2_models.py)); a retry keeps both. The model is drawn
uniformly, is not a launch setting and is not shown to the LLMs. A Complexa launch uses the
model derived from its candidate ID and the campaign seed; a Complexa result whose AF2 receipt
names another model than the launch requested keeps the model that ran and is flagged
(`af2_model_mismatch`). The canonical evaluation of a Proton paired arm, and its
evaluator-seed calibration repeats, use the model of the parent's canonical evaluation, so a
paired comparison holds the model fixed. `final_su.json` counts strict results per model and
`af2_model_mismatch` flags. Other profiles and optional observations use
`model_1_multimer_v3`; optional observations use seed 0.

## Decision models

Local Qwen profiles (`qwen4_32k_nothink`, the README default, and the Qwen3.6 profiles) serve
the model on `run.llm_gpu`, which is not in the GPU-hour denominator; the run records the
content hash of the weights (`model.content_sha256`) from the model manifest.

Claude profiles (`opus5_32k_medium`, `sonnet55_32k_medium`) use no local GPU
(`run.llm_gpu: null`): all allocated GPUs are scientific workers. Claude Code
exposes no temperature control; repeated calls sample provider defaults. Run
provenance records the CLI version, binary path and requested model; each call
records the resolved model IDs and usage. Remote weights have no local content
hash, so `model.content_sha256` is null. Results obtained with one decision model
do not transfer to another.

## Validation scope

Dependency checks, checkpoint loading, model inference and a completed campaign
are separate checks. Installation and representative inference (Complexa
generation, canonical AF2 evaluation and ProteinMPNN redesign) have been tested.
The asset collection's `VERSIONS.json` (asset release `1.1.0`) records its model
snapshots and validation scope. The software pins of this release are
in [config/reproducibility/](../config/reproducibility/).

Reconstructing the paper's tables additionally requires its campaign archives and
analyses; the asset bundle contains the input structures of the seven primary
benchmark targets ([assets](assets.md)). Contributor tests and release checks are
described in [CONTRIBUTING.md](../CONTRIBUTING.md).
