# Checkpoints and target structures

`trex setup` (see the [README](../README.md#installation)) downloads, verifies and
connects these assets. This page describes what they are and the same steps run by
hand, for partial downloads, site mirrors and audits.

Every file is downloaded from its official upstream source, pinned to an exact
revision in [assets_manifest.json](../config/reproducibility/assets_manifest.json),
which also records each file's byte size, SHA256 and license. Nothing is
redistributed from a T-REX server.

| Component | Size | Contents | Source |
| --- | ---: | --- | --- |
| `af2` | 5.59 GB | 15 AlphaFold2 parameter files, shared by canonical AF2 evaluation and Complexa | AlphaFold parameter archive (`alphafold_params_2022-12-06.tar`) |
| `proteinmpnn` | 0.03 GB | Four vanilla ProteinMPNN weight files | GitHub, fixed commit |
| `targets` | 0.001 GB | Seven benchmark target structures with their registered crops, chains and residue numbering | Proteina-Complexa GitHub, fixed commit |
| `documentation` | <0.001 GB | Guides, version records, citations, notices and the installation inputs in `setup/` | Written from the manifest |
| `complexa` | 7.03 GB | Proteina-Complexa protein-target checkpoint and autoencoder; only for the optional Complexa search modes | Hugging Face, fixed revision |
| `qwen` | 30.89 GB | Qwen3.6-27B-FP8 model snapshot; only for the local Qwen profiles (`trex setup --with-qwen`) | Hugging Face, fixed revision |
| `qwen4` | 60.20 GB | Qwen4-35B-A3B-FP8 model snapshot; only for the optional `qwen4_32k_nothink` profile (`trex setup --with-qwen4`) | Hugging Face, fixed revision |

`trex setup` installs the first four components, `qwen` only with
`--with-qwen` and `qwen4` only with `--with-qwen4`. To use the Complexa search modes, download `complexa` and rerun
`trex setup`, which then connects it:

```bash
python scripts/manage_assets.py fetch --root ../T-REX-assets --component complexa
```

The targets are BetV1, CbAgo, CD45, HER2, SC2RBD, IL7RA and PD-L1, the
seven primary benchmark targets; the `her2aav` target label refers to the human HER2
structure.

Weights of the method plugins (the default-pool BindCraft2, RFD4-Proteina and PXDesign,
and optional ones such as ESMFold2) are not part of this collection; each plugin README gives its
own download. Complexa ligand/AME checkpoints are not included.

## Download by hand

Run from the checkout with any Python 3.10–3.12 (the standard library is enough):

```bash
python scripts/manage_assets.py list
python scripts/manage_assets.py fetch --root ../T-REX-assets \
  --component af2 --component proteinmpnn --component targets --component documentation
python scripts/manage_assets.py fetch --root ../T-REX-assets --component complexa   # Complexa modes only
python scripts/manage_assets.py fetch --root ../T-REX-assets --component qwen   # local Qwen only
python scripts/manage_assets.py verify --root ../T-REX-assets
```

Each file is checked against its size and SHA256 before it is committed, and existing
files are reused only after the same check. A conflicting or corrupt existing file
causes an error; move it aside before retrying. No model code is loaded or executed.
Downloaded files are readable only by their owner (mode 0600); to share the asset
folder with your group, run `chmod -R g+rX ../T-REX-assets`.

## Connect assets to backend checkouts

First obtain the backend source trees described in the
[installation guide](installation.md#backend-sources). The public Complexa checkout
also supplies the AF2/ProteinMPNN source.

```bash
python scripts/manage_assets.py configure \
  --root ../T-REX-assets \
  --complexa-repo ./external/Proteina-Complexa \
  --community-repo ./external/Proteina-Complexa \
  --env-out .env.assets
source .env.assets
```

`configure` rehashes the checkpoints it links, checks for conflicts, then links the
weights into the Complexa and community-model trees. Existing byte-identical files
are kept; mismatched files and settings are never overwritten, and repeating the
command is safe. It connects the Qwen snapshot only when it is installed. Keep the
asset folder in place after configuring it.

The generated `.env.assets` exports asset and source-tree paths only. It does not
install Python environments, Foldseek, MMseqs2 or GPU drivers, and does not start the
LLM server. Copy the backend paths into your
[installation profile](running.md#installation-profile); `trex prepare` does not read
`.env.assets`.

## Site mirrors

A downloaded collection uses this layout:

```text
T-REX-assets/
  README.md  SETUP.md  VERSIONS.json  CITATIONS.md  THIRD_PARTY_NOTICES.md
  setup/
  checkpoints/
    complexa/  af2/  proteinmpnn/
    Qwen3.6-27B-FP8/        # with --with-qwen
    Qwen4-35B-A3B-FP8/      # with --with-qwen4
  targets/
    bindcraft_targets/  alpha_proteo_targets/
```

To serve it to other machines without internet access, any of these keeps the same
per-file checks:

```bash
# copy from a local or shared copy
python scripts/manage_assets.py fetch --root ../my-assets --source-dir /path/to/T-REX-assets
# download from a web mirror that preserves the manifest paths
python scripts/manage_assets.py fetch --root ../my-assets --base-url https://mirror.example.org/T-REX-assets
# pack a verified collection into one ZIP, then import it (trex setup --asset-zip does the same)
CORE="--component af2 --component proteinmpnn --component targets --component documentation"
python scripts/manage_assets.py build-zip --root /path/to/T-REX-assets --out T-REX-assets.zip $CORE
python scripts/manage_assets.py import-zip --archive T-REX-assets.zip --root ../my-assets $CORE
```

Each command acts on all components unless `--component` selects some; add
`--component qwen` to include the Qwen snapshot.

`import-zip` installs only manifest-declared files and rejects path traversal,
symlinks, duplicate entries and conflicting existing files. A mirror must keep the
README, notices and component license files with the weights: the collection has
multiple upstream licenses, and T-REX's MIT license does not replace them. See
[citations](citations.md) for official repositories and papers.

## Verification scope

`verify` checks every declared file's size and SHA256. File integrity does not
establish software installation or inference success; see
[installation](installation.md#check-the-installation) and
[reproducibility](reproducibility.md).
