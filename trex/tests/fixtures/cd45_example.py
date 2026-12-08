"""The CD45 example campaign (``examples/publication_campaign``), copied the way its README describes.

The README copies the folder outside the checkout, places ``T-REX-assets/.../CD45.pdb`` next to
``campaign.yaml`` and replaces the one ``/REPLACE/...`` path. The asset bundle is not part of the
repository, so ``copy_example`` writes a stand-in ``CD45.pdb``: chain A with the exact sequence of
the example context (residues 1-88, the numbering of ``target_residue_map.tsv``), backbone atoms on
a straight trace. Target identity checks read sequence, numbering and file hashes, which this
structure satisfies; no test that uses it measures geometry.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples" / "publication_campaign"
TARGET_ID = "05_CD45"
CAMPAIGN_NAME = "cd45-first-run"
ARCHIVE_PLACEHOLDER = "/REPLACE/absolute/path/to/trex-runs"


def sequence() -> str:
    """Chain A of the example target context."""
    return json.loads((EXAMPLE / "target.context.json").read_text())["target"]["sequence"]


def write_cd45_pdb(path: Path) -> Path:
    from trex.tests.fixtures.observation_structures import protomer, write_pdb
    return write_pdb(path, {"A": protomer(sequence(), angle=0.0)})


def copy_example(directory: Path, *, archive_root: Path | None = None, absolute: bool = False) -> Path:
    """Copy the example into ``directory`` (outside the checkout) and return its ``campaign.yaml``.

    Copying into an existing directory overwrites the example files there, so the copy restarts from
    the example as checked in. ``absolute=True`` rewrites the input paths as absolute ones (an operator
    copy whose derived definitions, written to another directory, still resolve every input).
    """
    shutil.copytree(EXAMPLE, directory, dirs_exist_ok=True)
    write_cd45_pdb(directory / "CD45.pdb")
    config = directory / "campaign.yaml"
    text = config.read_text()
    # Tests run without the plugin packages: replace the example's plugin generators
    # (BindCraft2, RFD4-Proteina, PXDesign) and the Complexa modes with the built-in Complexa beam search.
    plugins = ("    - bindcraft2\n    - rfd4_proteina\n    - pxdesign\n    - complexa_beam\n    - complexa_best_of_n\n"
               "    - complexa_fk_steering\n    - complexa_mcts\n")
    assert text.count(plugins) == 1
    text = text.replace(plugins, "    - complexa_beam\n")
    assert text.count(ARCHIVE_PLACEHOLDER) == 1
    config.write_text(text.replace(ARCHIVE_PLACEHOLDER, str(archive_root or directory / "runs")))
    if absolute:
        import yaml
        raw = yaml.safe_load(config.read_text())
        for section, key in (("target", "pdb"), ("target", "constraint"), ("target", "residue_map"),
                             ("execution", "tranche_config_path"), ("memory", "target_context_path")):
            raw[section][key] = str((directory / raw[section][key]).resolve())
        config.write_text(yaml.safe_dump(raw, sort_keys=False))
    return config
