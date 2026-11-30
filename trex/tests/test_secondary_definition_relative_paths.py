"""The authoring script derives a goals definition into a new directory from the CD45 example
copied as its README describes (relative input paths): the derived YAML still names the base's
target structure and residue map, and the definition loads."""
import importlib.util
from pathlib import Path

import yaml

from trex import campaign_entry as ce
from trex.tests.fixtures.cd45_example import copy_example

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("secondary_builder_relative_paths",
                                              ROOT / "scripts/prepare_secondary_definition.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
#: The goal of the CD45 example README.
HUMAN_AFFINITY = {"id": "human_affinity",
                  "description": "Improve binding affinity against the specified human target construct"}


def test_derivation_into_another_directory_keeps_relative_target_inputs_resolvable(tmp_path):
    base = copy_example(tmp_path / "cd45")  # relative paths, as the README copy has them
    target = yaml.safe_load(base.read_text())["target"]
    assert not Path(target["pdb"]).is_absolute() and not Path(target["residue_map"]).is_absolute()
    derived = builder.prepare(base, tmp_path / "goals", optimizers=[], goals=[dict(HUMAN_AFFINITY)])
    assert derived.parent == (tmp_path / "goals").resolve()
    written = yaml.safe_load(derived.read_text())["target"]
    for key in ("pdb", "residue_map"):
        assert written[key] == str((base.parent / target[key]).resolve())
    definition = ce.load_definition(derived)
    assert definition.target_pdb == (base.parent / "CD45.pdb").resolve()
    assert definition.residue_map == (base.parent / target["residue_map"]).resolve()
