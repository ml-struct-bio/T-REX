"""Binder-side diagnostic geometry and raw values; no pooled campaign statistics."""
from __future__ import annotations

import hashlib
import json

import pytest

from trex.target_context import load_context
from trex.target_diagnostics import PROTOCOL, geometry

PROTOMER = "AHH"


def _atom(serial, name, aa, chain, number, xyz, element):
    return (f"ATOM  {serial:5d} {name:<4s} {aa} {chain}{number:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00          {element:>2s}")


def _context(tmp_path):
    mouse = "AKH"
    data = {"schema": 'trex.target-context',
            "target": {"sequence": PROTOMER, "sequence_sha256": hashlib.sha256(PROTOMER.encode()).hexdigest(),
                       "residue_start": 25, "chain_ids": ["A", "B", "C"], "copies": 3},
            "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"}, "secondary_goals": [{"id": "fixture", "description": "Declared diagnostic endpoint."}]},
            "sources": {"s": {"url": "https://example.org/s"}},
            "claims": [{"id": "c", "scope": "model_scope", "source_ids": ["s"], "text": "fixture"}],
            "diagnostics": {"enabled_groups": ["ph_geometry", "mouse_conservation"], "histidine_positions": [26, 27], "mouse_sequence": mouse,
                            "mouse_sequence_sha256": hashlib.sha256(mouse.encode()).hexdigest(),
                            "ph_values": [6.0, 7.4]}}
    path = tmp_path / "context.json"
    path.write_text(json.dumps(data))
    return load_context(path)[0]


def _complex(path, binder):
    """Three AHH target chains (A/B/C, spaced 30 A) + binder D as described by ``binder``.

    ``binder`` is a list of ``(resname, [(atom_name, (dx, dy, dz), element), ...])`` placed beside
    chain B histidine 27 (the same geometry the multichain diagnostics fixture uses).
    """
    rows, serial = [], 0
    for k, chain in enumerate("ABC"):
        x0 = 30.0 * k
        for number, (aa, extra) in zip((25, 26, 27), (("ALA", []), ("HIS", []),
                                                      ("HIS", [("ND1", (1.0, 1.0, 0.0), "N"),
                                                               ("NE2", (1.5, 2.0, 0.0), "N")]))):
            base = (x0 + 4.0 * (number - 25), 0.0, 0.0)
            serial += 1
            rows.append(_atom(serial, "CA", aa, chain, number, base, "C"))
            for name, (dx, dy, dz), element in extra:
                serial += 1
                rows.append(_atom(serial, name, aa, chain, number, (base[0] + dx, base[1] + dy, dz), element))
    bx = 30.0 + 8.0  # chain B, residue 27
    for number, (aa, atoms) in enumerate(binder, start=1):
        serial += 1
        rows.append(_atom(serial, "CA", aa, "D", number, (bx + 1.5, 4.0 + 2.5 * (number - 1), 0.0), "C"))
        for name, (dx, dy, dz), element in atoms:
            serial += 1
            rows.append(_atom(serial, name, aa, "D", number,
                              (bx + 1.5 + dx, 4.0 + 2.5 * (number - 1) + dy, dz), element))
    path.write_text("\n".join(rows) + "\nTER\nEND\n")
    return path


# --------------------------------------------------------------------------- binder-side geometry

def test_binder_interface_histidine_is_measured_with_its_target_partners(tmp_path):
    """A binder His with a modelled imidazole beside the target: contact set, burial and the
    target Asp/Glu/His partner within 4 A."""
    binder = [("HIS", [("ND1", (0.0, -0.6, 0.0), "N"), ("NE2", (0.4, -1.4, 0.0), "N")]),
              ("ASP", [("OD1", (0.0, -0.5, 0.0), "O"), ("OD2", (0.6, -0.9, 0.0), "O")])]
    _identity, metrics, detail = geometry(_complex(tmp_path / "c.pdb", binder), _context(tmp_path))
    assert metrics["binder_his_total_count"] == 1
    assert metrics["binder_interface_his_count"] == 1
    assert metrics["binder_interface_asp_count"] == 1
    assert metrics["binder_his_min_target_distance_A"] < 5.0
    row = detail["binder_titratable_interface_residues"][0]
    assert row["binder_residue"] == 1 and row["in_contact_set_5A"] is True
    assert row["sidechain_atoms_missing"] is False
    assert 0.0 <= row["sidechain_rel_sasa_complex"] <= 1.0
    assert row["sidechain_rel_sasa_free_binder"] >= row["sidechain_rel_sasa_complex"]
    assert row["sidechain_rel_sasa_delta"] == pytest.approx(
        row["sidechain_rel_sasa_free_binder"] - row["sidechain_rel_sasa_complex"])
    # Target H27 (ND1/NE2) is the partner within 4 A; it is a His, not an acid, so no acid pair.
    assert [p["target_residue"] for p in row["target_partners_4A"]] == ["H"]
    assert metrics["binder_his_target_acid_pairs_4A"] == 0
    assert detail["binder_interface_titratable_counts"]["H"] == 1
    assert metrics["binder_buried_interface_his_count"] + metrics["binder_interface_his_burial_unknown_count"] <= 1


def test_binder_without_histidine_reports_zero_not_unknown(tmp_path):
    binder = [("ASP", [("OD1", (0.0, -0.5, 0.0), "O"), ("OD2", (0.6, -0.9, 0.0), "O")]), ("GLY", [])]
    _identity, metrics, detail = geometry(_complex(tmp_path / "c.pdb", binder), _context(tmp_path))
    assert metrics["binder_his_total_count"] == 0
    assert metrics["binder_interface_his_count"] == 0
    assert metrics["binder_buried_interface_his_count"] == 0
    assert metrics["binder_interface_his_burial_unknown_count"] == 0
    assert metrics["binder_his_target_acid_pairs_4A"] == 0
    assert detail["binder_titratable_interface_residues"] == []
    assert detail["binder_histidine_sidechains_missing"] == []
    assert "binder_his_min_target_distance_A" not in metrics


def test_binder_histidine_without_side_chain_is_unknown_never_buried(tmp_path):
    """A backbone-only His has no side-chain area: burial must be null, not 0 A^2 (= 'buried')."""
    binder = [("HIS", []), ("GLY", [])]
    _identity, metrics, detail = geometry(_complex(tmp_path / "c.pdb", binder), _context(tmp_path))
    assert detail["binder_histidine_sidechains_missing"] == [1]
    row = detail["binder_titratable_interface_residues"][0]
    assert row["sidechain_atoms_missing"] is True
    assert row["sidechain_rel_sasa_complex"] is None and row["buried_in_complex"] is None
    assert row["sidechain_rel_sasa_delta"] is None and row["target_partners_4A"] == []
    assert metrics["binder_buried_interface_his_count"] == 0
    assert metrics["binder_interface_his_burial_unknown_count"] == 1


def test_protocol_declares_the_binder_side_parameters_and_the_limitation(tmp_path):
    assert PROTOCOL["binder_titratable_residues"] == ["H", "D", "E", "K", "R"]
    assert PROTOCOL["binder_sidechain_burial_rel_sasa_max"] == 0.2
    from trex.target_diagnostics import assess_record
    assert callable(assess_record)




@pytest.mark.parametrize("unknown", [True, False], ids=["unmodelled-His-sidechain", "measured-zero-His"])
def test_real_burial_unknown_count_retains_one_versus_measured_zero(tmp_path, unknown):
    binder = ([("HIS", []), ("GLY", [])] if unknown else
              [("ASP", [("OD1", (0., -.5, 0.), "O"), ("OD2", (.6, -.9, 0.), "O")]),
               ("GLY", [])])
    _, metrics, detail = geometry(_complex(tmp_path / "pose.pdb", binder), _context(tmp_path))
    expected = 1 if unknown else 0
    assert metrics["binder_interface_his_burial_unknown_count"] == expected
    assert metrics["binder_buried_interface_his_count"] == 0
    assert metrics["binder_interface_his_count"] == expected
    if unknown:
        assert detail["binder_histidine_sidechains_missing"] == [1]


@pytest.mark.parametrize("partial", [False, True], ids=["mapped-substitution", "unresolved-correspondence"])
def test_real_mouse_identity_zero_retains_alignment_coverage_one_versus_zero(tmp_path, partial):
    from trex.tests.fixtures.mouse_diagnostic_chain_binding import _checked, _fixture
    _, context, pose = _fixture(tmp_path, partial=partial)
    context["objectives"] = {"allocation": {"profile": "su_per_worker_gpu_hour"}, "secondary_goals": [{"id": "ortholog", "description": "Declared construct comparison."}]}
    _, metrics, _ = geometry(pose, _checked(tmp_path, context))
    expected = 0. if partial else 1.
    assert metrics["human_mouse_interface_identity"] == 0.
    assert metrics["human_mouse_interface_alignment_coverage"] == expected
