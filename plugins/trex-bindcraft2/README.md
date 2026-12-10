# trex-bindcraft2

T-REX generator plugin for [BindCraft2](https://github.com/PacesaLab/BindCraft2),
registered as the family `bindcraft2`, part of the default method pool. Its native scores
are diagnostic only: designs earn SU only through the canonical AF2 evaluation
(`structure_refilter`). Pinned upstream: tag `v1.0.4`, commit
`d502f19a187a1bc8c05e833ca9cbab7bc1934fe7`. BindCraft v1 is not included
([adding methods](../../docs/adding_methods.md)).

## Setup

`scripts/install_default_pool.sh` (README installation step 3) already ran these steps; skip to [Check](#check).

Run from the folder that holds `T-REX` and `T-REX-assets`
([installation](../../README.md#installation)), on a host with internet access (no GPU
needed), with uv 0.11.1 on `PATH` and no Python or Conda environment active (`conda deactivate`
also for conda `base`). Keep
everything where the compute nodes can read it.

```bash
# 1. Adapter, in the T-REX controller environment
cd T-REX
source .venv-serving/bin/activate
uv pip install --python "$(command -v python)" -e plugins/trex-bindcraft2
deactivate
cd ..

# 2. BindCraft2 at the pinned commit, installed into BindCraft2-d502f19a/.venv
git clone https://github.com/PacesaLab/BindCraft2.git BindCraft2-d502f19a
cd BindCraft2-d502f19a
git checkout d502f19a187a1bc8c05e833ca9cbab7bc1934fe7
uv venv --seed --python 3.12 .venv
BINDCRAFT_AF2_PARAMS="$(cd .. && pwd)/T-REX-assets/checkpoints/af2" bash install.sh --no-weights
cd ..
```

The installer ends with `bindcraft: installed, designing on cuda13.` (or `cuda12`). No
weights to download: AlphaFold2 comes from `T-REX-assets/checkpoints/af2` and ProteinMPNN
ships with BindCraft2. GPU nodes with a CUDA 12-only driver and other installer notes:
[details](DETAILS.md#native-environment).

## Check

From the same folder (no GPU needed):

```bash
TREX_BINDCRAFT2_REPO="$PWD/BindCraft2-d502f19a" \
TREX_BINDCRAFT2_PYTHON="$PWD/BindCraft2-d502f19a/.venv/bin/python" \
TREX_BINDCRAFT2_AF2_PARAMS="$PWD/T-REX-assets/checkpoints/af2" \
TREX_DISABLE_ENTRYPOINT_BACKENDS=1 TREX_BACKEND_PLUGINS=trex_bindcraft2.adapter:create_adapter \
  T-REX/.venv-serving/bin/trex-backend validate
```

Expected output:

```text
OK	bindcraft2	Pinned backend, interpreter and checkpoints found; GPU validation is separate
Validated 1 backend extension(s).
```

A campaign reads the same three `TREX_BINDCRAFT2_*` paths from its installation profile;
`scripts/install_default_pool.sh` writes them to `installation.env`. A BindCraft2-only
campaign: [use in a campaign](DETAILS.md#use-in-a-campaign).

## Action parameters

The LLMs may set all of them when `execution.bindcraft2_settings_mode` is `adaptive`, as
in the example campaign ([settings modes](DETAILS.md#settings-modes)).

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

More: [details](DETAILS.md) (installation notes, inputs, outputs, tests). BindCraft2 is
distributed under the "BindCraft2 Source-Available License (Hosting-Restricted)"; see the
upstream licence before use. The AlphaFold2 parameters are CC BY 4.0 (DeepMind).
