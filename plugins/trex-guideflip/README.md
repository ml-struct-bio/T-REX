# trex-guideflip

T-REX generator plugin for GuideFlip: ADFlip prior plus AF2-Multimer gradient guidance,
followed by GuideFlip's own validation. It registers family `guideflip` through the
`trex.backends` entry point `guideflip = trex_guideflip.adapter:create_adapter`.

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-guideflip
```

Pinned upstream source revision: `6fbb2fd48af208e2adc92901c90a97cbcd9cf252`. Native scores are
diagnostic; SU comes only from canonical AF2.

## Runtime

`TREX_METHODS_RUNTIME` names an operator-owned JSON file with a `methods.guideflip` entry:

- `repo` (clean checkout at the pinned revision, containing `design.py`), `python`, `assets`
  (path -> SHA256).
- `prior_checkpoint` (ADFlip prior file) and `af2_params` (AF2 parameter directory); every file
  must be in `assets`.
- `guideflip_validation_protocol`: `native_af3_v1` (default; AF2, AF3 and AF2-monomer validation)
  or `af2_esmfold2_v1` (AF2 and AF2-monomer, plus an `esmfold2_full` runtime from
  `trex-esmfold2`). The latter is not equivalent to the AF3 protocol.
- `af3` with `python`, `script` and `model_dir` (required for `native_af3_v1`; script and model
  files must be in `assets`).
- Optional `jax_memory_fraction` (0.1–0.95, default 0.9), passed as `XLA_CLIENT_MEM_FRACTION`.
- With `trex prepare --certify`: `gpu_qualification`, plus `guideflip_profile_qualifications` with
  a passed receipt for every objective profile. `af2_esmfold2_v1` then also requires
  `execution.require_esmfold2: true`.

## Inputs and parameters

- Target: one structured chain; hotspots optional (author tokens); forbidden surfaces not
  supported. The target template is retained.
- Binder length: 25–250 residues.
- `num_designs`: 1–4 (default 1).
- `objective_profile`: `native_v1` (default, upstream design settings),
  `interface_confidence_v1` (modestly higher interface PAE/pTM loss weights) or
  `prior_favored_v1` (less retained AF-only logit weight and guidance relative to the ADFlip
  prior). Non-default profiles are exploratory.

## Outputs

A design is published only after every validator of the selected protocol completed. The native
tree is kept under `native/` (`design/`, `filter/<validator>/`). Per design: the first model of the
five-model native AF2 ensemble as `guideflip_af2_first_<i>.pdb`, `complex_<i>.pdb`,
`assessment_<i>.json` and `completed_<i>.json` (index zero-padded to four digits). Metrics are
five-model means from the native AF2 validation: `guideflip_interface_ptm`,
`guideflip_binder_plddt`, `guideflip_ipae_min` and `guideflip_irmsd`.

## Licence

See the upstream licences of GuideFlip, ADFlip, AlphaFold2/AF3 and their model weights.
