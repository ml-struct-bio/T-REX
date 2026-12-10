# Third-party tools and licences

T-REX's MIT licence covers this repository only. Each tool and model keeps its own
licence; check it before installing, using or redistributing. Licences are given
below only where this repository records them; otherwise see the upstream licence.

| Tool | Upstream | Licence |
|---|---|---|
| Proteina-Complexa | [NVIDIA-BioNeMo/Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa) | Code: Apache-2.0. Weights: NVIDIA Open Model License (keep the checkpoint `LICENSE` and `Notice`) |
| AlphaFold2 / AlphaFold-Multimer parameters | [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold) | Parameters: CC BY 4.0 |
| ColabDesign | [sokrypton/ColabDesign](https://github.com/sokrypton/ColabDesign) | See the upstream licence |
| ProteinMPNN | [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | Weights: MIT |
| BindCraft | [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft) | Code: MIT. `trex setup` uses only its bundled DSSP and DAlphaBall executables (for Complexa) |
| BindCraft2 | [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2) | BindCraft2 Source-Available License (Hosting-Restricted): offering it, or a service built on it, to third parties as a hosted service needs a separate commercial licence |
| RFD4-Proteina | [RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) | See the upstream licence |
| RFdiffusion3 (Foundry) | [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry) | See the upstream licence |
| PXDesign, PXDesignBench | [bytedance/PXDesign](https://github.com/bytedance/PXDesign) | PXDesignBench code: Apache-2.0. PXDesign: see the upstream licence |
| Protenix | [bytedance/Protenix](https://github.com/bytedance/Protenix) | See the upstream licence |
| ESMFold2, ESM-C | [Biohub/esm](https://github.com/Biohub/esm) | See the upstream licence |
| Boltz-2 | [jwohlwend/boltz](https://github.com/jwohlwend/boltz) | See the upstream licence |
| ArcRefine | [ken-osumi/ArcRefine](https://github.com/ken-osumi/ArcRefine) | See the upstream licence |
| Proton-PottsMPNN | [christian-creator/ProtonPottsMPNN](https://github.com/christian-creator/ProtonPottsMPNN) | See the upstream licence |
| GuideFlip | see its [plugin README](../plugins/trex-guideflip/README.md) | See the upstream licence |
| Foldseek | [steineggerlab/foldseek](https://github.com/steineggerlab/foldseek) | See the upstream licence |
| MMseqs2 | [soedinglab/MMseqs2](https://github.com/soedinglab/MMseqs2) | See the upstream licence |
| PROPKA (`diagnostics` extra) | PyPI package `propka` 3.5.1 | See the upstream licence |
| Qwen3.6-27B-FP8 (optional) | [Hugging Face snapshot](https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/ec4160bf26124fa57e6451d070ee0c459a36d5b7) | Weights: Apache-2.0 |
| Qwen4-35B-A3B-FP8 (README default) | [Hugging Face snapshot](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | Weights: Apache-2.0 |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm) | See the upstream licence |
| Claude Code | [code.claude.com](https://code.claude.com/docs/en/setup) | Anthropic's terms for your subscription |

The processed benchmark target structures come from the pinned Complexa data tree
(recorded licence CC BY 4.0); cite the original depositions. Research references
are in [docs/citations.md](citations.md).

## Modified upstream files

As required by the Apache License 2.0, Section 4(b): the patches in
`external/patches/` (packaged as `trex/data/external/patches/`) modify upstream
source when `trex setup`, `scripts/setup_complexa_env.py` or a runtime overlay
(`python -m trex.runtime_overlays`) applies them. Files changed by them are
modified by the T-REX authors and remain under their upstream licences. Base
commits are recorded in [runtime_overlays.json](../config/reproducibility/runtime_overlays.json)
and [production_stack.json](../config/reproducibility/production_stack.json).

| Patch | Upstream (licence) | Base commit | Change |
|---|---|---|---|
| `proteina_complexa-runtime-v2.patch` | Proteina-Complexa (Apache-2.0) | `5ae24b055d828918296f2aad63616b1f4cc0e491` | Records AF2 evaluation events, checkpoints and each AF2 receipt's predicted binder Cα coordinates in `src/proteinfoundation/` |
| `complexa-dependencies.patch` | Proteina-Complexa (Apache-2.0) | `5ae24b055d828918296f2aad63616b1f4cc0e491` | Dependency pins in `pyproject.toml` |
| `bindcraft-production.patch` | BindCraft (MIT) | `b971db42ba6e091afab63ccb30ae02215150a990` | Executable mode bits of `functions/DAlphaBall.gcc` and `functions/dssp` |
| `pxdesignbench-gpu-binding-v1.patch` | PXDesignBench (Apache-2.0) | `f6d0d72496c23ca1374df5943754f3454ae8c549` | Resolves child-process CUDA indices through the inherited visible-device list (`pxdbench/tools/base.py` and its callers) |
