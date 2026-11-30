# BindCraft2 settings: upstream defaults and adapter inputs

Pinned upstream: BindCraft2 `v1.0.4`, commit `d502f19a187a1bc8c05e833ca9cbab7bc1934fe7`.
No upstream file is patched. Usage is described in [README.md](README.md).

## What the adapter writes

Each launch writes `results/settings.json` containing only:

| Key | Value |
|---|---|
| `modality` | `binder` |
| `targets` | The copied input target with its selected chains, hotspots and coldspots (with a two-target profile: both targets, each with `weight` and `objective: target`) |
| `binder_lengths` | Requested binder length range |
| `campaign_seed` | Seed derived from the campaign seed, target ID and candidate ID |
| `project_folder` | The worker output directory |
| `save_design_trajectory` | `true`; keeps an extra diagnostic artifact and does not change design |
| `forced_targeting` | Only as described below |
| Action parameters | Only those the action sets explicitly (see README) |

Everything else, including losses, filters, stage steps, model choice, recycles,
autotune, desperation and native worker packing, is resolved by BindCraft2 itself.

## Upstream values in force

For a launch without action overrides, the pinned upstream resolves the following.
`scripts/native_settings_probe.py` compares the adapter's settings with BindCraft2's
own `load_settings` for identical inputs and checks these values.

| Setting | Upstream value |
|---|---|
| `sequence_candidates` | 10 |
| `enough_passing_sequences` | 3 |
| `autotune` / `desperation` | `true` / `true` |
| `compile_next_length` | `true` |
| `auto_multi_gpu` | `true`; native workers may share the one GPU T-REX assigns |
| `max_trajectories` | Not set: no attempt cap; the run ends at the requested number of accepted designs or when the host stops the worker |

## Forced targeting

- An explicit `forced_targeting` action value (0 or 1) sets the native flag to
  false or true.
- Otherwise, in the `inherit` and `locked` settings modes, `forced_targeting: true`
  is written when every target has at least one hotspot.
- In `adaptive` mode an omitted value is not written, so the upstream default
  (false) applies.

The launch manifest records the effective value.

## Locked mode

With `execution.bindcraft2_settings_mode: locked`, or `inherit` together with
`execution.official_binder_defaults: true`, the Planner may set only
`target_length_min`, `target_length_max` and `number_of_final_designs`.
`sequence_candidates` may only take the upstream value 10, and attempt caps, loss
weights and recycle overrides are rejected at launch. The launch manifest records
`settings_policy: upstream-defaults-locked`.

## Deviations from a plain upstream run

- `save_design_trajectory` is `true`.
- Each launch gets a fresh output directory; T-REX never reopens an earlier output
  directory.
- The worker removes inherited `BINDCRAFT_*` environment variables and sets
  `BINDCRAFT_AF2_PARAMS` and `BINDCRAFT_MPNN_WEIGHTS` from the pinned runtime.
