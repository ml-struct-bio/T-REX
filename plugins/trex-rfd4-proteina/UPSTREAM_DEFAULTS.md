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

## Hotspots

Upstream marks hotspots on atoms (`C_HOT`). For residue hotspots its docs select the whole residue
(`docs/how-to/input_prep/yaml-json.md:59`, `docs/examples/ppi_specificity_tutorial.ipynb`), and the
plugin does the same: every heavy atom of each author hotspot residue that has coordinates
(training samples hotspots only from real atoms, `src/rfproteina/transforms/utils/ppi_utils.py:40-42`).
The marked atoms are recorded per launch in `rfd4_hotspots.json`.

## Recorded deviations from the upstream run

- The published complex is the generated complex moved by one rigid transform into the input target
  frame; the raw upstream CIF is kept.
- Designs are published only after `rfd4-generate` exits with status 0.
