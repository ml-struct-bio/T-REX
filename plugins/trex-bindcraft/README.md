# trex-bindcraft

Optional T-REX generator plugin for [BindCraft](https://github.com/martinpacesa/BindCraft) (v1).
It registers family `bindcraft` through the `trex.backends` entry point
`bindcraft = trex_bindcraft.adapter:create_adapter`. It is not part of the default method pool,
and `trex setup` does not install it.

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-bindcraft
```

Upstream: BindCraft at pinned commit `b971db42ba6e091afab63ccb30ae02215150a990`. Native scores are
diagnostic; SU comes only from canonical AF2.

## Setup

Run on a host with internet access, outside any active Python or Conda environment, next to
the `T-REX` checkout, on storage the compute nodes can read.

```bash
git clone https://github.com/martinpacesa/BindCraft BindCraft-b971db42
git -C BindCraft-b971db42 checkout b971db42ba6e091afab63ccb30ae02215150a990
# As upstream's installer does; fileMode=false keeps the checkout clean for T-REX's pin check.
chmod +x BindCraft-b971db42/functions/dssp BindCraft-b971db42/functions/DAlphaBall.gcc
git -C BindCraft-b971db42 config core.fileMode false

# Python 3.10 environment from the pinned lock; PyRosetta comes from its official wheel index.
uv venv --python 3.10.20 BindCraft-b971db42/.venv
uv pip sync --python BindCraft-b971db42/.venv/bin/python T-REX/plugins/trex-bindcraft/requirements.lock.txt \
  --find-links https://west.rosettacommons.org/pyrosetta/quarterly/release.cxx11thread.serialization
uv pip check --python BindCraft-b971db42/.venv/bin/python

# ffmpeg with an H.264 encoder for upstream's design animations (its installer adds conda ffmpeg).
uv pip install --python BindCraft-b971db42/.venv/bin/python imageio-ffmpeg==0.6.0
ln -s "$(BindCraft-b971db42/.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" \
  BindCraft-b971db42/.venv/bin/ffmpeg

# AF2 parameters in <checkout>/params, the archive upstream's installer downloads.
mkdir -p BindCraft-b971db42/params
curl -L https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar \
  | tar -x -C BindCraft-b971db42/params
```

PyRosetta is separately licensed; make sure your use is covered before downloading it.

## Runtime

The native runtime file (see [plugins](../../docs/plugins.md)) needs a `methods.bindcraft` entry:

- `repo`: the clean checkout at the pinned commit; `python`: its `.venv/bin/python`.
- `assets`: path -> SHA256 of every file in `<repo>/params` (it must contain
  `params_model_{1..5}_multimer_v3.npz` and `params_model_{1..5}_ptm.npz`).
- `gpu_qualification` when using `trex prepare --certify`.

```bash
python - BindCraft-b971db42 <<'EOF'
import hashlib, json, pathlib, sys
repo = pathlib.Path(sys.argv[1]).resolve()
assets = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted((repo / "params").rglob("*")) if p.is_file()}
print(json.dumps({"methods": {"bindcraft": {"repo": str(repo),
      "python": str(repo / ".venv/bin/python"), "assets": assets}}}, indent=2))
EOF
```

The execution contract (`methods.bindcraft.execution_contract` in the runtime registry), for
example:

```json
"bindcraft": {
  "execution_contract": {
    "native_parameters": {
      "number_of_final_designs": {"type": "integer", "minimum": 1, "maximum": 4},
      "advanced_settings": {"enum": ["default_4stage_multimer", "default_4stage_multimer_mpnn_hardtarget"]}
    },
    "output_bound_semantics": {"kind": "bounded_initial_tranche", "initial_unique_limit": 8},
    "control_support": {"stop": true, "extend_current_process_lease": true,
                        "checkpoint_resume": false, "change_running_sample_count": false},
    "length_domain": {"minimum": 50, "maximum": 120}
  }
}
```

Then add `bindcraft` to `run.enabled_families` in `campaign.yaml`.

## Inputs and parameters

- Target: one chain. Hotspots are optional author tokens (for example `A56`) passed to
  `target_hotspot_residues`; without hotspots BindCraft lets AF2 choose the site (upstream
  `null`). Forbidden surfaces are not supported.
- Binder length: 25–250 residues (`lengths`).
- `number_of_final_designs`: 1–100 (default 4). Upstream stops after this many designs
  pass its filters; the job lease also stops it.
- `advanced_settings`: `default_4stage_multimer` (default, upstream's default) or
  `default_4stage_multimer_mpnn_hardtarget`. Filters are always upstream's
  `default_filters.json`.
- Trajectory seeds are drawn by upstream; the launch seed is recorded but not passed.

## Outputs

`bindcraft_settings.json`, BindCraft's native tree under `native/`, `native.log`, and for each
row of `native/mpnn_design_stats.csv` (every MPNN design BindCraft scored, whether it passed
or failed the filters) `complex_<i>.pdb`, `assessment_<i>.json` and `completed_<iiii>.json`.
The structure is the model BindCraft copied to `Accepted/` or `Rejected/`. Designs are
handed over while the job runs (every 60 s). Metrics: `bindcraft_passed_filters` (1 or 0),
`bindcraft_MPNN_score` and BindCraft's `Average_*` columns (`bindcraft_Average_i_pTM`, …).

## Licence

BindCraft is MIT licensed; PyRosetta, ColabDesign and the AF2 parameters keep their own
licences. This plugin does not redistribute upstream code or weights.
