# trex-bindcraft2: details

Background for the [README](README.md): installation notes, campaign settings, inputs,
outputs and tests. Only the pinned commit is accepted: other revisions, and checkouts with
modified or untracked files, are rejected.

## Installation notes

### Adapter

The adapter registers the `trex.backends` entry point
`bindcraft2 = trex_bindcraft2.adapter:create_adapter`. The controller does not need JAX or
BindCraft2. For a check in a shell you can instead register it explicitly with
`TREX_BACKEND_PLUGINS=trex_bindcraft2.adapter:create_adapter` and
`TREX_DISABLE_ENTRYPOINT_BACKENDS=1` (as in the README check); a family registered twice is
an error. Do not set either variable in an installation profile: `trex prepare` sets both
for the run and rejects a profile that sets them.

### Native environment

BindCraft2 needs Linux, Python 3.12 or newer and a GPU; there is no CPU installation.
Upstream's `install.sh` installs BindCraft2 editable into `.venv` inside the checkout,
adds the CUDA JAX wheels and then checks every module and checkpoint. Conda is not
needed. The clone is the installation: keep it where it can stay. Start in a shell with
no Python or Conda environment active (run `deactivate` or `conda deactivate` first),
because `install.sh` installs into an active environment instead of `.venv`.

- **Python version.** `install.sh` reuses an existing `.venv`. Without the `uv venv`
  line it builds one itself from the newest Python 3.12+ it finds; on a host whose
  system Python 3.14 has no development headers, building a dependency (`biotraj`)
  then fails with `Python.h: No such file or directory`. The `uv venv` line is the
  command `install.sh` runs, with the version fixed to 3.12.
- **Weights.** `--no-weights` skips upstream's 5.3 GB AlphaFold2 download, and
  `BINDCRAFT_AF2_PARAMS` lets the installer's final check use the parameters
  `trex setup` already installed. Without T-REX assets, leave both out; then
  `install.sh` downloads the parameters to `~/.cache/bindcraft/alphafold`.
- **Accelerator.** `install.sh` picks the JAX wheels from the CUDA version that
  `nvidia-smi` reports, and assumes CUDA 13 on a host without an NVIDIA driver. Match
  the compute nodes, not the install host: if they differ, name it, for example
  `bash install.sh cuda12 --no-weights` for V100 or older cards or a driver that serves
  only CUDA 12.
- **Success.** The installer ends with `bindcraft: installed, designing on cuda13.`
  (or `cuda12`). `.venv` and `bindcraft.egg-info` are in upstream's `.gitignore`, so
  the checkout stays clean (`git status --porcelain` prints nothing).

### Weights

T-REX does not redistribute weights.

- **ProteinMPNN**: shipped inside the BindCraft2 repository, so the pinned checkout
  already contains the file preflight checks,
  `bindcraft/weights/proteinmpnn/weights_neutral/v_48_020.npz`.
- **AlphaFold2**: use the `af2` component that `trex setup` installed,
  `T-REX-assets/checkpoints/af2` ([assets](../../docs/assets.md)). It holds the 15
  `params_model_*.npz` files of the DeepMind release `alphafold_params_2022-12-06.tar`,
  the archive BindCraft2 itself downloads (`ALPHAFOLD_PARAMETER_URL` in upstream
  `bindcraft/model_weights.py`). Preflight needs `params_model_{1..5}_multimer_v3.npz`
  and `params_model_{1,2}_ptm.npz`, directly in the directory or under `params/`.
  Upstream's own cache (`~/.cache/bindcraft/alphafold` after `bash install.sh`) works
  too. To download the archive yourself, unpack it outside the BindCraft2 checkout,
  because preflight rejects untracked files there:

  ```bash
  mkdir -p <af2_dir>
  curl -L -o alphafold_params_2022-12-06.tar https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
  tar -xf alphafold_params_2022-12-06.tar -C <af2_dir> && rm alphafold_params_2022-12-06.tar
  ```

  To check the files against the SHA256 values T-REX records:

  ```bash
  jq -r '.files[] | "\(.sha256)  \(.path)"' T-REX/config/reproducibility/af2_parameters_manifest.json \
    | (cd T-REX-assets/checkpoints/af2 && sha256sum -c -)
  ```

The AlphaFold2 parameters are CC BY 4.0 (DeepMind). The shipped ProteinMPNN weights are
MIT (upstream `bindcraft/weights/README.md`).

### Configuration

A run reads three absolute paths from the installation profile you pass to `trex prepare`.
`launch.sbatch` clears `TREX_*` variables exported in the submitting shell, so they must be
in the profile.

| Variable | Value |
|---|---|
| `TREX_BINDCRAFT2_REPO` | The clean BindCraft2 checkout at the pinned commit |
| `TREX_BINDCRAFT2_PYTHON` | `.venv/bin/python` in that checkout; `import bindcraft` must resolve to the checkout |
| `TREX_BINDCRAFT2_AF2_PARAMS` | The AlphaFold2 parameter directory |

`scripts/install_default_pool.sh` already writes these keys to `installation.env`. Without
it, from the directory that holds `T-REX`, `T-REX-assets` and `BindCraft2-d502f19a`:

```bash
cat >> "$STUDY_DIR/installation.env" <<EOF
TREX_BINDCRAFT2_REPO=$PWD/BindCraft2-d502f19a
TREX_BINDCRAFT2_PYTHON=$PWD/BindCraft2-d502f19a/.venv/bin/python
TREX_BINDCRAFT2_AF2_PARAMS=$PWD/T-REX-assets/checkpoints/af2
EOF
```

### Check

Preflight checks the revision, the clean checkout, the interpreter (`import bindcraft`
must come from the checkout) and the checkpoints; it does not run GPU inference.
`trex-backend validate` runs the preflight of every loaded plugin and stops at the first
failure, so the README check registers only this plugin. To confirm that JAX sees the GPU,
run inside a GPU allocation, from the directory that holds `BindCraft2-d502f19a`:

```bash
BindCraft2-d502f19a/.venv/bin/python -c "import jax; print(jax.devices())"
```

One `CudaDevice` per GPU is the expected answer; `[CpuDevice(id=0)]` means the
accelerator wheels do not match the node ([accelerator](#native-environment)). A campaign
worker refuses to run on the CPU.

## Use in a campaign

In `campaign.yaml`:

- add `bindcraft2` to `run.enabled_families`, next to `structure_refilter`, which
  scores its designs;
- set `execution.bindcraft2_settings_mode` ([settings modes](#settings-modes)). The example
  contract in `plugin_contracts.json` lists all 15 parameters, so with
  `execution.official_binder_defaults: true`, as in the example campaign, it needs
  `adaptive`; otherwise prepare stops with
  `qualified parameter ... is not a declared native API parameter`.

The runtime registry needs the BindCraft2 execution contract
([plugins](../../docs/plugins.md)) and a `methods_runtime` file. BindCraft2 reads
nothing from that file, so `{"methods": {}}` is enough when no other plugin is
selected. For a BindCraft2-only campaign, in the study directory copied from
[examples/publication_campaign](../../examples/publication_campaign/README.md):

```bash
cd "$STUDY_DIR"
echo '{"methods": {}}' > methods_runtime.json
jq --slurpfile plugins plugin_contracts.json \
   --arg path "$PWD/methods_runtime.json" \
   --arg sha "$(sha256sum methods_runtime.json | cut -d' ' -f1)" \
   '.methods.bindcraft2 = $plugins[0].methods.bindcraft2
    | .methods_runtime = {path: $path, sha256: $sha}' \
   runtime_registry.json > runtime_registry.bindcraft2.json
```

Then run the [prepare command](../../docs/first_run.md) with
`--runtime-registry "$STUDY_DIR/runtime_registry.bindcraft2.json"` and
`--require-method bindcraft2`; prepare fails if BindCraft2 is not selected.

### Settings modes

`execution.bindcraft2_settings_mode` (exported to the controller as
`TREX_BINDCRAFT2_SETTINGS_MODE`) controls which BindCraft2 settings the Planner may change:

| Mode | Planner-settable parameters |
|---|---|
| `inherit` (default) | All [action parameters](README.md#action-parameters), unless `execution.official_binder_defaults: true`, which then behaves like `locked`. |
| `adaptive` | All action parameters, regardless of `execution.official_binder_defaults`. |
| `locked` | Only `target_length_min`, `target_length_max` and `number_of_final_designs`; `sequence_candidates` must stay 10. |

Omitted parameters are not written, so the pinned upstream defaults apply. Explicit
values are recorded in the launch manifest; out-of-range values are rejected, never
clamped. [UPSTREAM_DEFAULTS.md](UPSTREAM_DEFAULTS.md) lists exactly what the adapter
writes and which upstream defaults remain in force.

`sequence_candidates` is the registry work proxy (proposals per trajectory), not total
work or AF2 evaluations; the host charges measured GPU hours.

## Inputs and execution

- Target: a PDB or mmCIF file, copied byte-for-byte. One to three distinct
  one-character author chains are used as selected; the plugin never crops or picks
  a domain. Residues must be standard amino acids with complete N/CA/C backbones, no
  insertion codes, no alternate locations and author numbers 1–9999.
- Hotspots and forbidden surfaces (coldspots) are explicit author tokens such as
  `A54`. Missing, duplicate or overlapping tokens are rejected. An empty hotspot
  list means unconstrained generation on the supplied target.
- Binder: one protein chain of 25–250 residues. Peptides, antibody formats and
  automatic hotspot discovery are not supported.
- GPU: the worker requires exactly one visible GPU, verifies that JAX sees it and
  refuses CPU fallback. BindCraft2's memory-aware native workers may share that GPU.
- Seed: derived from the campaign seed, target ID and candidate ID; recorded, not
  an action parameter.
- Stopping: upstream stops after `number_of_final_designs` accepted designs (or
  `max_trajectories`, if set). The campaign GPU/wall budget also stops the worker;
  the adapter's hard ceiling is seven days. The host parses the output every 60 s
  while the worker runs, so completed designs are handed over early.
- No automatic resume: a nonempty output directory is refused. Interrupted output
  remains on disk for inspection.

## Outputs

Worker output (`<launch>/results/`) holds `settings.json`, the launch manifest
`trex_bindcraft2_launch.json`, the input copy and BindCraft2's native tree
(`1_Trajectories/`, `2_Refolded/`, `3_Ranked/`). The parser:

- Reads candidates from `2_Refolded/!_Refolded.csv` with
  `2_Refolded/Complexes/<design>.cif`, and `3_Ranked/!_Ranked.csv` with its CIFs.
  Rows are joined by recipe and binder sequence, never by file-name suffix. Passed
  and rejected refolded candidates are both emitted as diagnostic results.
- Writes `trex_candidates/<result_id>.pdb` (input target chain IDs and author
  numbering, binder as its own chain; coordinates unchanged at PDB precision) and
  `<result_id>.chain-map.json`. The native CIF is never rewritten. The pinned
  BindCraft2 writer omits `_atom_site.occupancy`; for CIFs stamped with the pinned
  revision the parser fills it with 1.0 in memory only and records that in the chain map.
- Writes `trex_native_ledger.json`, listing every final with its eligibility. CSV
  rows without a CIF, incomplete trailing CSV lines and failed identity checks become
  `not_eligible` entries with a reason; stage-1 trajectories are logged as attempts.

Native metrics use the `bindcraft2_native_` prefix (every numeric CSV column except
identifiers and `Timing`):

- `pLDDT`, `pTM`, `i_pTM`, `i_pDAE` and related confidences stay 0–1;
  `bindcraft2_native_pLDDT_percent` is pLDDT × 100.
- `i_pAE` and `pAE` stay normalised by 31 Å; `bindcraft2_native_iPAE_angstrom` is
  i_pAE × 31.
- Values outside their declared unit are dropped and named in `native_unit_violation`,
  never rescaled.
- `Binder_RMSD` is BindCraft2's free/bound comparison, not canonical scRMSD.
  `Timing` is text and stays in the native CSV.

None of these are canonical `pLDDT`/`iPAE`/`binder_scRMSD` metrics, binding
affinities or SU.

## Tests

`python -m pytest plugins/trex-bindcraft2/tests` runs CPU tests with a mocked worker;
no GPU, model or LLM is used. Passing them does not show that GPU inference works.

## Upstream and licence

- [Pinned source](https://github.com/PacesaLab/BindCraft2/tree/d502f19a187a1bc8c05e833ca9cbab7bc1934fe7)
- [Input settings](https://github.com/PacesaLab/BindCraft2/blob/d502f19a187a1bc8c05e833ca9cbab7bc1934fe7/bindcraft/settings.py)
- [Output definitions](https://github.com/PacesaLab/BindCraft2/blob/d502f19a187a1bc8c05e833ca9cbab7bc1934fe7/docs/source/outputs.md)

BindCraft2 is distributed under the "BindCraft2 Source-Available License
(Hosting-Restricted)"; see the upstream licence before use. AF2 and other model
weights keep their own licences. This plugin does not redistribute upstream source
or weights; see [weights](#weights).
