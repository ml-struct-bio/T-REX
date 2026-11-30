# Checkpoints and target structures

The main [README](../README.md#installation)
downloads, verifies and configures this collection as part of `trex setup`.
The commands below are component-level alternatives for mirrors, partial
downloads and audits.

Use the asset manager from a T-REX source checkout with Python 3.10–3.12.
Upstream downloads use the Python standard library; Google Drive downloads
use the optional `assets` dependency. The pinned manifest records each
file's byte size, SHA256, source URL and component license.

```bash
python scripts/manage_assets.py list
python scripts/manage_assets.py fetch --root ../T-REX-assets
python scripts/manage_assets.py verify --root ../T-REX-assets
```

The full collection is about **52.0 GB (48.4 GiB)**. The command above uses
pinned upstream URLs. The public ZIP below is the simplest full-bundle download.
Both paths validate bytes before committing files and reuse existing files only
after checking their SHA256. A conflicting or corrupt existing file causes an
error; move it aside before retrying. No model code is loaded or executed.

For a smaller download, repeat `--component` as needed:

```bash
python scripts/manage_assets.py fetch --root ../T-REX-assets \
  --component targets --component proteinmpnn
```

| Component | Approximate size | Contents |
| --- | ---: | --- |
| `complexa` | 7.03 GB | Protein-target checkpoint and autoencoder |
| `af2` | 5.59 GB | 15 AF2 parameter files, shared by AF2 evaluation and Complexa |
| `proteinmpnn` | 0.03 GB | Four vanilla ProteinMPNN weight files |
| `colabdesign_bindcraft` | 0.05 GB | Eight converted ProteinMPNN weights, AF2 template array and licenses of the ColabDesign package used by BindCraft (v1); kept because the published bundle pins it, not used by T-REX methods |
| `documentation` | <0.001 GB | Setup, version records, citations, notices, compatible environment locks and required patches |
| `boltzgen` | 8.41 GB | BoltzGen model cache; not used by T-REX campaigns |
| `qwen` | 30.89 GB | Exact Qwen3.6-27B-FP8 model snapshot |
| `targets` | 0.002 GB | Seven study structures, preserving the registered crops, chains and residue numbering |

The target bundle contains BetV1, CbAgo, CD45, HER2, SC2RBD, IL7RA and PD-L1, the
seven primary benchmark targets. The `her2aav` target label refers to the human
HER2 structure. The minimal CD45 run needs the `complexa`, `af2`, `proteinmpnn` and
`targets` components. Complexa ligand/AME checkpoints and unrelated model caches
are not included.
Additional models used only in separate post-hoc analyses are outside this
production-controller asset collection.

## Download the ZIP from Google Drive

A public ZIP is available from the file-specific Google Drive link below.
The release size and SHA256 are pinned in
[assets_release.json](../config/reproducibility/assets_release.json). Run these
commands from the checkout with the controller environment active and uv 0.11.1 on
`PATH`; `.venv-serving` has no pip. In a pip-based environment, use
`python -m pip install -e '.[assets]'` instead of the first line.

```bash
uv pip install --python "$(command -v python)" -e '.[assets]'
TREX_ASSET_DRIVE_URL='https://drive.google.com/file/d/1QkXn7AoHD-pasiHoIx5o08TlTrWjrqKx/view?usp=share_link'
python scripts/manage_assets.py fetch --root ../T-REX-assets \
  --drive-url "$TREX_ASSET_DRIVE_URL"
```

The downloader resumes supported interrupted transfers, checks the entire ZIP
against the release hash, then checks each extracted file against the asset
manifest. It keeps the ZIP (44.8 GB, or 41.8 GiB) in `.trex-downloads/` next to the asset
root (`../.trex-downloads/` here, also when `trex setup` downloads it) for reuse:
allow about **100 GB of free space** for the ZIP and the extracted assets (about
52 GB, or 48.4 GiB), plus space for the software environments and campaign outputs. Setup does
not delete the ZIP. Once
`python scripts/manage_assets.py verify --root ../T-REX-assets` passes, you can
delete it: setup and verification use only the extracted files.

Extracted files are readable only by their owner (mode 0600). To share the asset
root with your group, run `chmod -R g+rX ../T-REX-assets`. Google Drive access restrictions
or download quotas can stop a transfer; direct upstream downloads remain
available with the first command on this page.

If you downloaded the ZIP manually, import it with the same per-file checks:

```bash
python scripts/manage_assets.py import-zip \
  --archive /absolute/path/to/T-REX-assets.zip --root ../T-REX-assets
```

Imports install manifest-declared files, including setup/version/citation documents,
and reject path traversal, symlinks, duplicate ZIP entries and conflicting existing
files. ZIP64 support is required for this large archive.

## Connect assets to backend checkouts

First obtain the backend source trees described in the
[installation guide](installation.md#backend-sources).
The public Complexa checkout also supplies the study's AF2/ProteinMPNN source.

For existing source trees, run:

```bash
python scripts/manage_assets.py configure \
  --root ../T-REX-assets \
  --complexa-repo ./external/Proteina-Complexa \
  --community-repo ./external/Proteina-Complexa \
  --env-out .env.assets
source .env.assets
```

`configure` rehashes the checkpoints it links, checks for conflicts, then connects
the weights using symlinks. AF2 files are linked into the Complexa and community-model trees.
Existing byte-identical files are kept; mismatched files and settings
are never overwritten. Repeating the command with the same arguments is safe.
Keep the asset folder in place after configuring it.

The `colabdesign_bindcraft` component and `setup/bindcraft_requirements.lock.txt`
(with its copy `config/trex/bindcraft_requirements.lock.txt`) belong to the
published asset bundle, whose inventory is pinned, so they stay in it. T-REX no
longer installs or verifies a BindCraft (v1) environment: BindCraft2 is the
supported BindCraft integration ([BindCraft2](../plugins/trex-bindcraft2/README.md)),
and BindCraft v1 can be added as a plugin ([adding methods](adding_methods.md)).

The generated `.env.assets` exports asset and source-tree paths only. It does
not install Python environments, Foldseek, MMseqs2 or GPU drivers,
and does not start the LLM server. Copy the backend paths into your
[installation profile](running.md#installation-profile); `trex prepare`
does not read `.env.assets`.

## Local bundles and a publication mirror

A collected bundle uses this layout:

```text
T-REX-assets/
  manifest.json
  README.md
  THIRD_PARTY_NOTICES.md
  SETUP.md
  VERSIONS.json
  CITATIONS.md
  setup/
  checkpoints/
    complexa/
    af2/
    proteinmpnn/
    colabdesign_bindcraft/
    boltzgen/
    Qwen3.6-27B-FP8/
  targets/
    bindcraft_targets/
    alpha_proteo_targets/
```

To copy a downloaded bundle into another location with content verification:

```bash
python scripts/manage_assets.py fetch --root ../my-assets \
  --source-dir /absolute/path/to/T-REX-assets
```

`fetch --base-url HTTPS_URL` downloads from a mirror that preserves the manifest
paths. Use a release-specific URL or a fixed Hugging Face dataset commit. A mirror
must publish the README, manifest, notices and component license files with the
weights. The collection has multiple upstream licenses; T-REX's MIT license
does not replace them.

The release size and hash are recorded in `assets_release.json`. Upload the ZIP
unchanged so that hash remains valid. The extracted collection is about 52.01 GB.
See [upstream citations](citations.md) for official repositories and papers.

Use matching code and asset releases: `SETUP.md`, `VERSIONS.json` and the
`setup/` installation profiles are included in the manifest. An older bundle
with different file contents fails the current manifest check.
For complete installation commands, follow the [installation guide](installation.md).

The bundle's `SETUP.md` still describes the earlier launcher: it mentions a T-REX
`.env` and, in its last section, says to run `bash scripts/submit.sh --check`
before submitting. That launcher and file are no longer part of T-REX; prepare
and submit a run as in the [README](../README.md#minimal-first-run-cd45). The
bundle is not edited, because the hashes of its files are pinned in
[assets_manifest.json](../config/reproducibility/assets_manifest.json) and the hash
of the published ZIP in `assets_release.json`.

## Verification scope

Release checks cover ZIP integrity and each declared file's SHA256. File
integrity does not establish software installation or inference success; see
[installation](installation.md) and [reproducibility](reproducibility.md). The
pinned upstream download route is independent of Google Drive.
