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

The native runtime is an operator-owned JSON file with a `methods.guideflip` entry:

- `repo` (clean checkout at the pinned revision, containing `design.py`), `python`, `assets`
  (path -> SHA256).
- `prior_checkpoint` (ADFlip prior file) and `af2_params` (AF2 parameter directory); every file
  must be in `assets`.
- `guideflip_validation_protocol`: `native_af3_v1` (default; AF2, AF3 and AF2-monomer validation)
  or `af2_esmfold2_v1` (AF2 and AF2-monomer validation). `af2_esmfold2_v1` also needs
  `trex-esmfold2` and a `methods.esmfold2_full` entry in the same file. Its results list
  `esmfold2_full` as a pending downstream assessment, but T-REX does not schedule that
  evaluation automatically. It is not equivalent to the AF3 protocol.
- `af3` with `python`, `script` and `model_dir` (required for `native_af3_v1`; script and model
  files must be in `assets`).
- Optional `jax_memory_fraction` (0.1–0.95, default 0.9), passed as `XLA_CLIENT_MEM_FRACTION`.
- With `trex prepare --certify`: `gpu_qualification`, plus `guideflip_profile_qualifications` with
  a passed receipt for every objective profile. `af2_esmfold2_v1` cannot be used with `--certify`.

### Weights

T-REX does not redistribute weights; download them from upstream
([ykiiiiii/GuideFlip](https://github.com/ykiiiiii/GuideFlip)).

- ADFlip prior: shipped in the repository as `adflip/adflip_inference.pt`, so
  the pinned checkout already contains it.
- AF2 parameters: the upstream installer downloads the DeepMind release
  `alphafold_params_2022-12-06.tar` and extracts its ten `params_model_{1..5}_multimer_v3.npz`
  and `params_model_{1..5}_ptm.npz` files to `<checkout>/.cache/alphafold` (ignored by git).

```bash
git clone https://github.com/ykiiiiii/GuideFlip GuideFlip-6fbb2fd4
git -C GuideFlip-6fbb2fd4 checkout 6fbb2fd48af208e2adc92901c90a97cbcd9cf252
cd GuideFlip-6fbb2fd4 && bash installation/install.sh   # also creates the guideflip Conda environment
```

Then set `prior_checkpoint=<checkout>/adflip/adflip_inference.pt` and
`af2_params=<checkout>/.cache/alphafold`. To reuse an existing AF2 parameter directory, for
example the `af2` component that `trex setup` installs ([assets](../../docs/assets.md)), run
`bash installation/install.sh --alphafold-params <af2_dir>` instead and set `af2_params` to it.
To check the AF2 files against the SHA256 values T-REX records (from the T-REX checkout):

```bash
jq -r '.files[] | "\(.sha256)  \(.path)"' config/reproducibility/af2_parameters_manifest.json \
  | (cd <af2_params> && sha256sum -c --ignore-missing -)
```

AF3 (`native_af3_v1` only): AF3 model weights are not publicly downloadable. Obtain them from
Google DeepMind following the
[official AF3 instructions](https://github.com/google-deepmind/alphafold3/blob/main/docs/installation.md)
and their terms of use, then run `bash installation/install_af3.sh --model-dir <af3_weights>`.
That installs AF3 at the revision GuideFlip pins (`608edb684db9f6fd0e677fea01c4cefc60f8a8aa`)
and writes `installation/.guideflip-af3.json` with the `python`, `script` and `model_dir`
values for the `af3` entry.

GuideFlip and ADFlip are MIT; the AlphaFold2 parameters are CC BY 4.0 (DeepMind).

Runtime file: `methods.guideflip`; see [plugins](../../docs/plugins.md).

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
`assessment_<i>.json` and `completed_<iiii>.json`. Metrics are
five-model means from the native AF2 validation: `guideflip_interface_ptm`,
`guideflip_binder_plddt`, `guideflip_ipae_min` and `guideflip_irmsd`.

## Licence

See the upstream licences of GuideFlip, ADFlip, AlphaFold2/AF3 and their model weights.
