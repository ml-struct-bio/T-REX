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
and the lock files in `config/trex/` (`bindcraft_requirements.lock.txt` is kept only
because the published asset bundle pins it; no T-REX environment uses it). Backend
source revisions installed by
`trex setup` are in [production_stack.json](../config/reproducibility/production_stack.json);
the patched backend overlays and their base commits are in
[runtime_overlays.json](../config/reproducibility/runtime_overlays.json).
`trex-validate --target <target> --enabled-families ... --require-backends
--verify-backend-revisions` ([check the installation](installation.md#check-the-installation))
checks the installed backend revisions against the reviewed pins; `trex prepare`,
`trex preflight` and `trex design` (except `--dry-run`) always run the same check.

## Configuration and output semantics

Output binder and target chain roles are verified before clustering, export and
panel selection; results with unresolved roles are excluded.

A standalone AF2 rescore (`python -m trex.af2_refilter_runner`) defaults to
`--protocol af2_refold`, `--observation-profile canonical_af2_binder_aligned` and
`--seed 0`. To rescore a design of the CD45 example, whose `structural_campaign` profile
evaluates with `canonical_af2_structural`, pass
`--observation-profile canonical_af2_structural`, the evaluation's
seed (`--seed`, `execution_input.seed` in its `af2_refilter_result.json`) and its model
(`--model-names`, `scoring_protocol.model_names` in the same file), with the design's target
and binder chains. A Complexa design under that profile is judged by Complexa's own AF2 check
during generation and has no `af2_refilter_result.json`: its row records the model
(`af2_model_name`), run with 3 recycles and the initial guess. A campaign with
`execution.strict_thresholds` also passes its
evaluation policy (`--evaluation-policy`, the `af2_evaluation_policy.json` written beside
each evaluation). The recycle, initial-guess and multimer defaults (3, the designed complex,
`--use-multimer`) are the campaign defaults, and `--model-names` defaults to
`model_1_multimer_v3`, the model of the other profiles; `--no-use-multimer` turns multimer off. The campaign command, built in
[`trex/backends/af2.py`](../trex/backends/af2.py), passes every option explicitly.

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

## Decision models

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
The asset collection's `VERSIONS.json` records the validation scope of asset release
`0.1.3-publication`; its BindCraft and BoltzGen environment entries describe
environments that this release does not create. The software pins of this release are
in [config/reproducibility/](../config/reproducibility/).

Reconstructing the paper's tables additionally requires its campaign archives and
analyses; the asset bundle contains the input structures of the seven primary
benchmark targets ([assets](assets.md)). Contributor tests and release checks are
described in [CONTRIBUTING.md](../CONTRIBUTING.md).
