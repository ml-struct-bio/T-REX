# RFD4-Proteina upstream defaults used by the plugin

Upstream references are to RosettaCommons/RFD4-Proteina at `bc004fe6` (v0.0.3).

| Setting | Plugin value | Upstream source |
|---|---|---|
| Weights | HF `nvidia/RFD4-Proteina` @ `a06e2509` | `configs/inference.yaml:29-30` |
| Designs per launch (`num_samples`) | 8 | binder recipe `num_replicates=8 batch_size=8`, `docs/how-to/cookbook.md:62-63` |
| Batch | largest divisor of the count <= 8 up to 384 tokens, 1 above | recipe batch 8; upstream advises testing the longest input at batch 1 |
| Recycling (`recycle_preset`) | `medium` -> `medium/front_loaded` | default `thinking_medium` (`configs/inference.yaml:8`) = `medium/front_loaded` (`configs/recycle_strategy/thinking_medium.yaml`); PPI table: front-loaded 120/180/300 passes |
| Sampling steps | default 60; explicit 40/60/80 with matching recycle bands | `configs/recycle_strategy/medium/front_loaded.yaml` |
| Target conditioning | `C_CRDGRP` backbone N,CA,C,O, one group for all target chains; `C_SEQ` target | `docs/how-to/input_prep/yaml-json.md:220-224` |
| Refolding oracle | off (`'~metrics'`) | `docs/how-to/binder-in-10-lines.md` |
| `prevalidate_inputs` | true (default false) | `configs/inference.yaml:65` |
| `skip_existing` | false (default true) | `configs/inference.yaml:68` |
| `compile_lengths` | upstream default (128...1024) | `configs/inference.yaml:51` |

## Hotspot atoms (T-REX choice, not an upstream default)

Upstream marks hotspots per atom. Training samples hotspot atoms uniformly from target atoms within
4.5 A of the binder, count geometric(p=0.2), capped at 10 % of them
(`src/rfproteina/transforms/utils/ppi_utils.py:24-140`, `configs/design_tasks/presets/all_off.yaml:73-84`);
the upstream PD-L1 example marks two hand-picked side-chain atoms per residue. T-REX hotspots are
residues, so the plugin maps each residue to atoms present with coordinates:

- `exposed_sidechain` (default): the side-chain heavy atom with the largest SASA in the
  unbound target (Biopython Shrake-Rupley defaults; ties by atom name; CA when no side-chain atom).
- `terminal_sidechain`: side-chain atom(s) farthest from CA by bond count along the side chain.
- `whole_residue`: all present heavy atoms.

The chosen atoms are recorded per launch in `rfd4_hotspots.json`.

## Recorded deviations from the upstream run

- The published complex is the generated complex moved by one rigid transform into the input target
  frame; the raw upstream CIF is kept.
- Designs are published only after `rfd4-generate` exits with status 0.
