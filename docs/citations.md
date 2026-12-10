# Upstream software and citations

Cite T-REX using the code repository's `CITATION.cff`. Also credit the software,
models and data used in your work. The repositories below are official sources.
The software revisions of this release are recorded in
[config/reproducibility/](../config/reproducibility/); model snapshots are recorded in
the asset collection's `VERSIONS.json` and in
[config/reproducibility/assets_manifest.json](../config/reproducibility/assets_manifest.json)
(asset release `1.1.0`).
A citation does not replace a license.

| Component | Official source | Research reference |
| --- | --- | --- |
| Proteina-Complexa | [NVIDIA-BioNeMo/Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa) | Didi et al., *Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute*, ICLR 2026. [Paper](https://openreview.net/forum?id=qmCpJtFZra) |
| BindCraft | [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft) | Pacesa et al., *One-shot design of functional protein binders with BindCraft*, Nature (2025). [DOI](https://doi.org/10.1038/s41586-025-09429-6) |
| AlphaFold2 | [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold) | Jumper et al., *Highly accurate protein structure prediction with AlphaFold*, Nature (2021). [DOI](https://doi.org/10.1038/s41586-021-03819-2) |
| AlphaFold-Multimer | [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold) | Evans et al., *Protein complex prediction with AlphaFold-Multimer* (2021). [DOI](https://doi.org/10.1101/2021.10.04.463034) |
| ProteinMPNN | [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | Dauparas et al., *Robust deep learning-based protein sequence design using ProteinMPNN*, Science (2022). [DOI](https://doi.org/10.1126/science.add2187) |
| ColabDesign | [sokrypton/ColabDesign](https://github.com/sokrypton/ColabDesign) | Cite the software and the relevant AlphaFold/ProteinMPNN work above. |
| Foldseek | [steineggerlab/foldseek](https://github.com/steineggerlab/foldseek) | van Kempen et al., *Fast and accurate protein structure search with Foldseek*, Nature Biotechnology (2023). [DOI](https://doi.org/10.1038/s41587-023-01773-0) |
| MMseqs2 | [soedinglab/MMseqs2](https://github.com/soedinglab/MMseqs2) | Steinegger and Söding, *MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets*, Nature Biotechnology (2017). [DOI](https://doi.org/10.1038/nbt.3988); for clustering, *Clustering huge protein sequence sets in linear time*, Nature Communications (2018). [DOI](https://doi.org/10.1038/s41467-018-04964-5) |
| Qwen3.6-27B-FP8 (optional) | [QwenLM official GitHub organization](https://github.com/QwenLM); [exact model snapshot](https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/ec4160bf26124fa57e6451d070ee0c459a36d5b7) | Qwen Team, *Qwen3.6-27B: Flagship-Level Coding in a 27B Dense Model* (2026). [Model release](https://qwen.ai/blog?id=qwen3.6-27b) |
| Qwen4-35B-A3B-FP8 (README default) | [QwenLM official GitHub organization](https://github.com/QwenLM); [exact model snapshot](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | Qwen Team, *Qwen4-35B-A3B* (2026). [Model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm) | Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP (2023). [Paper](https://arxiv.org/abs/2309.06180) |

The processed target structures are downloaded from the pinned public
Complexa data tree; individual source URLs and hashes are in the asset manifest,
and attribution is retained in `targets/ATTRIBUTION.txt`. Cite original structure
depositions where applicable. Checkpoint license notices remain beside each model.

## Optional methods and observations

These tools run only when a campaign selects them. Their pinned revisions are
recorded with each plugin or adapter. The references are those the pinned
upstream sources ask users to cite; where none is recorded, cite the software.

| Component | Official source | Research reference |
| --- | --- | --- |
| PXDesign | [bytedance/PXDesign](https://github.com/bytedance/PXDesign) | Ren et al., *PXDesign: Fast, Modular, and Accurate De Novo Design of Protein Binders*, bioRxiv (2025). |
| Protenix (observations; PXDesign's scorer) | [bytedance/Protenix](https://github.com/bytedance/Protenix) | Zhang et al., *Protenix-v2: Broadening the Reach of Structure Prediction and Biomolecular Design*, bioRxiv (2026). [DOI](https://doi.org/10.64898/2026.04.10.717613); Zhang et al., *Protenix-v1: Toward High-Accuracy Open-Source Biomolecular Structure Prediction*, bioRxiv (2026). [DOI](https://doi.org/10.64898/2026.02.05.703733); ByteDance AML AI4Science Team et al., *Protenix - Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction*, bioRxiv (2025). [DOI](https://doi.org/10.1101/2025.01.08.631967) |
| ESMFold2 (Design, Fast, Full) | [Biohub/esm](https://github.com/Biohub/esm) | Candido et al., *Language Modeling Materializes a World Model of Protein Biology*, preprint (2026). [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.06.03.729735) |
| Boltz-2 | [jwohlwend/boltz](https://github.com/jwohlwend/boltz) | Passaro et al., *Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction*, bioRxiv (2025). [DOI](https://doi.org/10.1101/2025.06.14.659707) |
| ArcRefine | [ken-osumi/ArcRefine](https://github.com/ken-osumi/ArcRefine) | Osumi, *ArcRefine improves de novo binder designs while preserving binding modes*, Zenodo (2026). [DOI](https://doi.org/10.5281/zenodo.23115832) |
| Proton-PottsMPNN | [christian-creator/ProtonPottsMPNN](https://github.com/christian-creator/ProtonPottsMPNN) | Jacobsen et al., *pH-sensitive binder design with Proton-PottsMPNN* (2026). [DOI](https://doi.org/10.64898/2026.09.30.755438). It extends PottsMPNN: Birnbaum and Keating, PNAS (2026). [DOI](https://doi.org/10.1073/pnas.2535494123) |
| BindCraft2 | [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2) | Cite the software and BindCraft above. |
| RFD4-Proteina | [RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) | Cite the software. |
| RFdiffusion3 and Foundry | [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry) | Butcher et al., *De novo Design of All-atom Biomolecular Interactions with RFdiffusion3*, bioRxiv (2025). [DOI](https://doi.org/10.1101/2025.09.18.676967); Corley et al., *Accelerating biomolecular modeling with AtomWorks and RF3*, bioRxiv (2025). [DOI](https://doi.org/10.1101/2025.08.14.670328) |

Some of these tools restrict use or hosting; see
[third-party tools and licences](third_party.md).
