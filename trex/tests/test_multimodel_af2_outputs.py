"""Multi-MODEL AF2 outputs.

When an LLM-chosen ``structure_refilter`` parent_model_refold runs AF2-Multimer with
``model_1_multimer_v3 .. model_5_multimer_v3``, ColabDesign ``save_pdb(get_best=False)``
writes MODEL 1-5 into one PDB, each with the trimer merged into chain A (456
residues) and the binder as chain B (98 residues); a post-hoc aggregate restoration
rejects such a file ("Aggregate restoration requires one PDB model").

There is no post-hoc aggregate restoration here (``af2_refilter_runner`` restores
physical chain boundaries inside ColabDesign's per-MODEL writer), and in a
campaign no AF2 call can use more than ``model_1_multimer_v3``. These tests pin both
facts, and that every reader a trimer structure can reach fails closed on a multi-MODEL file.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.af2_protocol import refilter_protocol
from trex.execution.tranche_controller import TrancheController

REPO = Path(__file__).resolve().parents[2]
AA3 = ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
       "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")
PROTOMER = tuple(AA3[(7 * i + 3) % 20] for i in range(152))   # 3 x 152 = 456 (observed core)
BINDER = tuple(AA3[(11 * i + 5) % 20] for i in range(98))
FIVE_MODELS = [f"model_{k}_multimer_v3" for k in range(1, 6)]


def _atoms(chain: str, residues, *, start: int, model_shift: float, y: float, serial: int):
    lines = []
    for i, name in enumerate(residues):
        number = start + i
        for atom, element, dx, dy in (("N", "N", 0.0, 0.0), ("CA", "C", 1.4, 0.0),
                                      ("C", "C", 2.1, 1.3), ("O", "O", 1.8, 2.5)):
            serial += 1
            lines.append(f"ATOM  {serial:5d} {atom:^4s} {name:3s} {chain}{number:4d}    "
                         f"{i * 3.8 + dx + model_shift:8.3f}{y + dy:8.3f}{1.0 + model_shift:8.3f}"
                         f"  1.00 90.00          {element:>2s}\n")
    return lines, serial


def colabdesign_native_pdb(path: Path, n_models: int) -> Path:
    """ColabDesign binder-mode native layout: merged 456-residue target A + 98-residue binder B.

    Each MODEL has distinct coordinates (shift = model index), as five weight sets give.
    """
    out = []
    for k in range(1, n_models + 1):
        out.append(f"MODEL{k:8}\n")
        target, serial = _atoms("A", PROTOMER * 3, start=1, model_shift=float(k), y=0.0, serial=0)
        binder, _ = _atoms("B", BINDER, start=1, model_shift=float(k), y=30.0, serial=serial)
        out += target + ["TER\n"] + binder + ["TER\n", "ENDMDL\n"]
    path.write_text("".join(out) + "END\n")
    return path


def test_five_model_merged_native_pdb_is_rejected_not_truncated(tmp_path):
    """The reported file shape: a structure-bearing reader never keeps only MODEL 1."""
    native = colabdesign_native_pdb(tmp_path / "native.pdb", 5)
    from trex.observations.structure import StructureMappingError, read_chains
    with pytest.raises(StructureMappingError, match="Exactly one structure model"):
        read_chains(native)

    from trex.proton.structures import read_parent
    with pytest.raises(ValueError, match="Multiple models"):
        read_parent(native, "B", "A")


def test_five_model_native_pdb_rejected_by_bindcraft2_reader(tmp_path):
    structures = pytest.importorskip("trex_bindcraft2.structures")
    with pytest.raises(ValueError, match="Exactly one structure model"):
        structures.read_structure(colabdesign_native_pdb(tmp_path / "native.pdb", 5))


def test_modern_canonical_evaluator_rejects_any_ensemble_protocol():
    """Every canonical L passes _verify_evaluator; a 5-model protocol never becomes canonical L."""
    ensemble = refilter_protocol("af2_refold", model_names=FIVE_MODELS, num_recycles=6,
                                 use_initial_guess=True)
    with pytest.raises(ValueError, match="advisory prediction protocol"):
        TrancheController._verify_evaluator(SimpleNamespace(), {"scoring_protocol": ensemble})


def test_modern_tranche_refuses_planner_structure_refilter_launch():
    """The refold that failed elsewhere (LLM parent_model_refold, 5 models) cannot be reserved."""
    refold = SimpleNamespace(method_family="structure_refilter", candidate_id="refold",
                             config_delta={"model_names": ",".join(FIVE_MODELS), "num_recycles": 6})
    with pytest.raises(ValueError, match="admitted obligations"):
        TrancheController.reserve_candidates(SimpleNamespace(), [refold], request_id="r")
