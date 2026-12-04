# trex-bindcraft2

T-REX generator plugin for [BindCraft2](https://github.com/PacesaLab/BindCraft2),
registered as the opt-in family `bindcraft2`. It is T-REX's supported BindCraft
integration; the original BindCraft (v1) is not built in and can be added as a
plugin ([adding methods](../../docs/adding_methods.md)).
BindCraft2 runs in its own environment. Its native scores are diagnostic only:
designs earn strict/SU credit only through the canonical `structure_refilter` AF2
evaluation.

Pinned upstream: PacesaLab/BindCraft2 tag `v1.0.4`, commit
`d502f19a187a1bc8c05e833ca9cbab7bc1934fe7`. Other revisions, and checkouts with
modified or untracked files, are rejected.

## Install

1. Install the adapter into the controller environment. The controller does not
   need JAX or BindCraft2.

   ```bash
   uv pip install --python "$(command -v python)" -e plugins/trex-bindcraft2
   ```

   This registers the `trex.backends` entry point
   `bindcraft2 = trex_bindcraft2.adapter:create_adapter`. For checks in a shell, such as
   `trex-backend list`, you can instead register it explicitly with
   `TREX_BACKEND_PLUGINS=trex_bindcraft2.adapter:create_adapter`; use
   one route only, because a family registered twice is an error
   (`TREX_DISABLE_ENTRYPOINT_BACKENDS=1` turns off entry-point discovery). Do not set
   either variable in an installation profile: `trex prepare` sets both for the run and
   rejects a profile that sets them.
2. Install BindCraft2 at the pinned commit into its own Python 3.12+ environment
   with CUDA JAX, following the upstream instructions.
3. Set the native runtime paths in the installation profile; `launch.sbatch` clears
   `TREX_*` variables exported in the submitting shell. For `trex-backend validate`,
   export them in the shell as well. All must be absolute:

   | Variable | Value |
   |---|---|
   | `TREX_BINDCRAFT2_REPO` | Clean BindCraft2 checkout at the pinned commit. It must contain BindCraft2's ProteinMPNN weights under `bindcraft/weights/proteinmpnn/`. |
   | `TREX_BINDCRAFT2_PYTHON` | Interpreter of the BindCraft2 environment; `import bindcraft` must resolve to the checkout. |
   | `TREX_BINDCRAFT2_AF2_PARAMS` | AF2 parameter directory with `params_model_{1..5}_multimer_v3.npz` and `params_model_{1,2}_ptm.npz` (directly or under `params/`). |

4. Check registration and preflight with `trex-backend list` and
   `trex-backend validate`. Preflight checks the revision, clean checkout,
   interpreter and checkpoints; it does not run GPU inference.

## Weights

T-REX does not redistribute weights; download them from upstream.

- ProteinMPNN: BindCraft2 ships its ProteinMPNN checkpoints in the repository, so the pinned
  checkout already contains the file preflight checks,
  `bindcraft/weights/proteinmpnn/weights_neutral/v_48_020.npz` (6,681,030 B).
- AlphaFold2: the DeepMind release `alphafold_params_2022-12-06.tar` (5,587,968,000 B), the
  archive BindCraft2 itself downloads (`ALPHAFOLD_PARAMETER_URL` in upstream
  `bindcraft/model_weights.py`). Unpack it outside the checkout: preflight rejects a checkout
  with untracked files, so do not put the parameters in `bindcraft/weights/alphafold/`.

```bash
git clone https://github.com/PacesaLab/BindCraft2 BindCraft2-d502f19a
git -C BindCraft2-d502f19a checkout d502f19a187a1bc8c05e833ca9cbab7bc1934fe7
mkdir -p <af2_dir>
curl -L -o alphafold_params_2022-12-06.tar https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
tar -xf alphafold_params_2022-12-06.tar -C <af2_dir> && rm alphafold_params_2022-12-06.tar
```

Set `TREX_BINDCRAFT2_AF2_PARAMS=<af2_dir>`; the archive unpacks its 15 `params_model_*.npz`
files and `LICENSE` directly into it. Upstream `bindcraft fetch-weights` (run by its
`install.sh`) downloads the same archive to `~/.cache/bindcraft/alphafold`
(`$BINDCRAFT_WEIGHTS/alphafold` when that variable is set); that directory works too, as does
the `af2` component that `trex setup` installs ([assets](../../docs/assets.md)). To check the
files against the SHA256 values T-REX records, run from the T-REX checkout:

```bash
jq -r '.files[] | "\(.sha256)  \(.path)"' config/reproducibility/af2_parameters_manifest.json \
  | (cd <af2_dir> && sha256sum -c -)
```

The AlphaFold2 parameters are CC BY 4.0 (DeepMind). The shipped ProteinMPNN weights are MIT
(upstream `bindcraft/weights/README.md`).

## Enable in a campaign

Add `bindcraft2` (and `structure_refilter`, which scores its designs) to
`run.enabled_families`. To be selected by `trex prepare`, the family also needs an
execution contract, `methods.bindcraft2.execution_contract`, in the runtime registry
([runtime registry](../../docs/running.md#runtime-registry));
[plugin_contracts.json](../../examples/publication_campaign/plugin_contracts.json) has an
example. The contract may narrow the [action parameters](#action-parameters); the LLMs can
only choose values inside the contract's ranges. The registry must also name a
`methods_runtime` file, as for every plugin method, although BindCraft2 reads nothing from it;
`{"methods": {}}` is enough when no other plugin is selected.

`execution.bindcraft2_settings_mode` (exported to the
controller as `TREX_BINDCRAFT2_SETTINGS_MODE`) controls which BindCraft2 settings the
Planner may change:

| Mode | Planner-settable parameters |
|---|---|
| `inherit` (default) | All parameters below, unless `execution.official_binder_defaults: true`, which then behaves like `locked`. |
| `adaptive` | All parameters below, regardless of `execution.official_binder_defaults`. |
| `locked` | Only `target_length_min`, `target_length_max` and `number_of_final_designs`; `sequence_candidates` must stay 10. |

Omitted parameters are not written, so the pinned upstream defaults apply. Explicit
values are recorded in the launch manifest; out-of-range values are rejected, never
clamped. [UPSTREAM_DEFAULTS.md](UPSTREAM_DEFAULTS.md) lists exactly what the adapter
writes and which upstream defaults remain in force.

## Action parameters

| Parameter | Type | Range |
|---|---|---|
| `max_trajectories` | integer | 1–1000 (absent: no attempt cap) |
| `sequence_candidates` | integer | 1–128 (upstream default 10; sequence proposals per trajectory) |
| `number_of_final_designs` | integer | 1–100 |
| `design_recycles` | integer | 1–16 |
| `target_length_min`, `target_length_max` | integer | 25–250, min ≤ max (binder length) |
| `forced_targeting` | integer | 0 or 1 (native false/true) |
| `weights_interface_pae` | number | 0–0.2 |
| `weights_interface_contacts` | number | 0–2 |
| `weights_iptm_loss` | number | 0–0.1 |
| `weights_plddt_loss` | number | 0–0.2 |
| `weights_binder_pae` | number | 0–0.8 |
| `weights_binder_contacts` | number | 0–2 |
| `weights_compactness` | number | 0–1 |
| `weights_binder_helicity` | number | −0.5–0.2 |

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

## Optional two-target profile

Set `TREX_BINDCRAFT2_TARGET_PROFILE` to an absolute JSON file to design one shared
binder sequence against two structured targets (for example, two species
orthologues). A prepared run cannot use a two-target profile: `trex prepare` rejects an
installation profile that sets this variable, and `launch.sbatch` clears `TREX_*` variables
exported in the submitting shell.

```json
{
  "schema": "trex.bindcraft2.targets.v1",
  "primary": "human",
  "targets": [
    {"name": "human", "target_id": "YOUR_TARGET_ID", "pdb": "/abs/path/human.pdb",
     "chain": "A", "hotspots": [], "taxon_id": 9606, "weight": 1},
    {"name": "mouse", "target_id": "YOUR_SECOND_TARGET_ID", "pdb": "/abs/path/mouse.pdb",
     "chain": "A", "hotspots": [], "taxon_id": 10090, "weight": 1}
  ],
  "evaluation_conditions": [
    {"id": "human_binding", "target": "human", "pH": null,
     "quantity": "binding", "desired": "detected"}
  ]
}
```

- Top-level keys: `schema` (exactly the value above), `primary`, `targets` (exactly
  two) and optional `evaluation_conditions`. No other keys are accepted.
- Each target requires `name` (unique, `[a-z][a-z0-9_]{0,31}`), `target_id` (unique,
  nonempty), `pdb` (absolute PDB/mmCIF path), `chain` (one author chain, different
  from the binder chain), `hotspots` (list, may be empty) and `taxon_id` (positive
  NCBI taxon ID, an operator declaration). Optional: `coldspots` (list), `weight`
  (finite, > 0, default 1) and `pdb_sha256` (pins the file). Sites are validated
  per target; residue numbers are never copied between targets.
- The primary target must match the campaign input exactly: target ID, file
  checksum, chain, hotspots and forbidden surfaces. The campaign target must
  therefore be a single chain.
- Each evaluation condition has exactly `id` (unique identifier), `target` (a target
  name), `pH` (`null` or 0–14) and `quantity`/`desired`, which must be
  `binding`/`detected`, `binding`/`not_detected` or `affinity`/`measure`.
  BindCraft2 has no pH input: conditions are recorded as `unmeasured` assay requests
  and never passed to the model.

With a profile, each design is one result whose primary-target complex goes to the
canonical route; only the primary target is canonically evaluated. Both complexes
are kept (`trex_candidates/<result_id>_<name>.pdb` and chain maps), plus
`<result_id>_<stage>.conditions.json`. Metrics become
`bindcraft2_native_<name>_<metric>` per target, `bindcraft2_native_shared_<metric>`
for single-valued columns, and `bindcraft2_native_joint_interface_confidence` (the
worse of the two targets' i_pAE-derived confidences; absent if either is missing). A
design missing either target structure is not emitted. Native scores do not
establish cross-species binding, pH selectivity or affinity.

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
or weights; see [Weights](#weights).
