# trex-boltzgen

Optional T-REX generator plugin for [BoltzGen](https://github.com/HannesStark/boltzgen). It
registers family `boltzgen` through the `trex.backends` entry point
`boltzgen = trex_boltzgen.adapter:create_adapter`. It is not part of the default method pool,
and `trex setup` does not install it.

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-boltzgen
```

Upstream: BoltzGen at pinned commit `31d9d9b9c72245b4ed6fe8742d6fbf4e1a3552a0`. Native scores
are diagnostic; SU comes only from canonical AF2.

## Setup

Run on a host with internet access, outside any active Python or Conda environment, next to
the `T-REX` checkout, on storage the compute nodes can read.

```bash
git clone https://github.com/HannesStark/boltzgen BoltzGen-31d9d9b9
git -C BoltzGen-31d9d9b9 checkout 31d9d9b9c72245b4ed6fe8742d6fbf4e1a3552a0

# Python 3.12 environment from the pinned lock, then the checkout itself (editable).
uv venv --python 3.12.13 BoltzGen-31d9d9b9/.venv
uv pip sync --python BoltzGen-31d9d9b9/.venv/bin/python T-REX/plugins/trex-boltzgen/requirements.lock.txt
uv pip install --python BoltzGen-31d9d9b9/.venv/bin/python --no-deps -e BoltzGen-31d9d9b9
uv pip check --python BoltzGen-31d9d9b9/.venv/bin/python

# Model weights and molecule data (about 6 GB); compute nodes then run offline.
BoltzGen-31d9d9b9/.venv/bin/boltzgen download all --cache "$PWD/boltzgen-cache"
```

The lock includes PyTorch 2.14.0 with CUDA 13 runtime libraries; check the driver on your GPU
nodes.

## Runtime

The native runtime file (see [plugins](../../docs/plugins.md)) needs a `methods.boltzgen` entry:

- `repo`: the clean checkout at the pinned commit; `python`: its `.venv/bin/python` (the
  `boltzgen` command must be next to it, and `boltzgen` must import from `<repo>/src`).
- `cache`: the `--cache` directory above.
- `assets`: path -> SHA256 of every file in `cache`.
- `gpu_qualification` when using `trex prepare --certify`.

```bash
python - BoltzGen-31d9d9b9 boltzgen-cache <<'EOF'
import hashlib, json, pathlib, sys
repo, cache = (pathlib.Path(p).resolve() for p in sys.argv[1:3])
assets = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(cache.rglob("*")) if p.is_file()}
print(json.dumps({"methods": {"boltzgen": {"repo": str(repo), "python": str(repo / ".venv/bin/python"),
      "cache": str(cache), "assets": assets}}}, indent=2))
EOF
```

The execution contract (`methods.boltzgen.execution_contract` in the runtime registry), for
example:

```json
"boltzgen": {
  "execution_contract": {
    "native_parameters": {"num_designs": {"type": "integer", "minimum": 4, "maximum": 64}},
    "output_bound_semantics": {"kind": "bounded_initial_tranche", "initial_unique_limit": 4},
    "control_support": {"stop": true, "extend_current_process_lease": true,
                        "checkpoint_resume": false, "change_running_sample_count": false},
    "length_domain": {"minimum": 50, "maximum": 120}
  }
}
```

Then add `boltzgen` to `run.enabled_families` in `campaign.yaml`.

## Inputs and parameters

- Target: a PDB file with one to three chains, no `SEQRES` records and no two identical
  chains (the plugin refuses others). Every target chain is included whole.
- Hotspots are optional author tokens (for example `A105`). They become BoltzGen
  `binding_types` residues, written as BoltzGen's 1-based residue index: for a PDB without
  `SEQRES`, a residue's position in its chain (`A105` in a chain starting at 101 is `5`).
  Forbidden surfaces are not supported.
- Binder: one protein chain, 10–250 residues (`sequence: lo..hi`).
- `num_designs`: 4–1000 intermediate designs (default 16). Upstream filtering then selects
  its final quality and diversity set of 4 designs (`--budget 4`).
- Protocol `protein-anything`; every other setting is the upstream default. Upstream exposes
  no seed; the launch seed is recorded but not passed.

## Outputs

`boltzgen_design.yaml`, BoltzGen's native tree under `native/`, `native.log`, and for each row
of `native/final_ranked_designs/final_designs_metrics_4.csv` `complex_<i>.pdb`,
`assessment_<i>.json` and `completed_<iiii>.json`. The structure is BoltzGen's refolded
complex in `final_4_designs/`. Designs are returned when the pipeline has finished
filtering; a job stopped earlier returns none. Metrics: the numeric columns of that table
(`boltzgen_design_to_target_iptm`, `boltzgen_min_design_to_target_pae`, …).

## Licence

BoltzGen code and weights are MIT licensed. This plugin does not redistribute upstream code
or weights.
