# trex-esmfold2-r

Multichain ESMFold2 complex prediction used by the `esmfold2_complex_prediction` structure
observation. The method family is `esmfold2_r_multichain` (role: refilter, evidence kind:
independent evaluation). It is not a Planner backend and has no `trex.backends` entry point: the
observation worker `observation_esmfold2_r`
(`trex.observations.backends:esmfold2_r_observation`) loads it as
`trex_esmfold2_r.adapter:definition`.

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-esmfold2
uv pip install --python "$(command -v python)" -e plugins/trex-esmfold2-r
```

It reuses the `trex-esmfold2` package (models, fold settings, asset checks) and the same
upstream code ([Biohub/esm](https://github.com/Biohub/esm), pinned commit
`43b4548b86762edfa747b07d5f440aad3c33acee`). Results are advisory observations: not
canonical AF2 metrics, SU, binding or pH evidence.

## Runtime

The native runtime JSON file needs a `methods.esmfold2_r_multichain` entry with the same fields as
`esmfold2_full` in [trex-esmfold2](../trex-esmfold2/README.md): `repo`, `python`, `assets`,
`models` (including `biohub/ESMFold2` and `biohub/ESMC-6B`), `hf_hub_cache` and `ccd_path`.
`design_source_overlay` is rejected. If the observation's sample plan includes the Fast
checkpoint, `biohub/ESMFold2-Fast` must also be pinned.

### Weights

T-REX does not redistribute weights. Download `biohub/ESMC-6B`, `biohub/ESMFold2` and, if
needed, `biohub/ESMFold2-Fast` from Hugging Face at the commits and with the commands in
[trex-esmfold2 Weights](../trex-esmfold2/README.md#weights) (the `fetch` helper and its first
three lines, about 52 GB, or 78 GB with Fast); `ccd_path` is the `ccd.pkl` described there.

For a prepared run, list this file in the runtime registry as
`"methods_runtime": {"path": "<absolute path>", "sha256": "<SHA256>"}`
([runtime registry](../../docs/running.md#runtime-registry)). `trex prepare` copies it into the
run and sets `TREX_METHODS_RUNTIME` to the copy; it rejects an installation profile that sets
`TREX_METHODS_RUNTIME`. For standalone checks, export `TREX_METHODS_RUNTIME` with the file's
path in the shell.

## Inputs and protocol

- One parent complex: a target of one to three chains plus one binder of 25–250 residues.
  Hotspots are not used.
- Every physical chain is its own `ProteinInput` (target chains in launch order, then the
  binder); identical target chains stay separate. Token and chain order are verified for every
  sample.
- Sequence only: query-only MSA, no templates; fold settings as for `esmfold2_full`.
- Sample plan: the `sample_seeds` and `sample_models` fixed by the observation protocol
  (checkpoints `esmfold2_full`, `esmfold2_fast`; default `esmfold2_full` only). Every sample
  is published; none is selected by score.

## Outputs

Per sample `i`: `sample_<i>.cif`, `confidence_<i>.npz` (`pae`, `plddt_fraction` and, when the
model returns it, `pair_chains_iptm`), `complex_<i>.pdb`, `assessment_<i>.json` and
`completed_<iiii>.json` (only the completion marker is zero-padded to four digits, for example
`completed_0000.json`). Metrics:
`esmfold2_r_multichain_iptm`, `esmfold2_r_multichain_ptm` and
`esmfold2_r_multichain_binder_plddt_fraction`.

## Licence

See the upstream licence of ESM and of each ESMFold2/ESM-C model.
