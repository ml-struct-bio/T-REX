"""Fixtures and helpers that ``test_target_diagnostics_multichain.py`` shares with other test modules."""

import hashlib
import json
from trex.target_context import load_context


PROTOMER = "AHH"


def _atom(serial, name, aa, chain, number, xyz, element):
    return (f"ATOM  {serial:5d} {name:<4s} {aa} {chain}{number:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00          {element:>2s}")


def _complex(path):
    """Three identical AHH chains (A/B/C, spaced 30 A) + binder D (ASP, GLY) next to chain B H27."""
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
    binder_x = 30.0 + 8.0  # chain B, residue 27
    serial += 1
    rows.append(_atom(serial, "CA", "ASP", "D", 1, (binder_x + 1.5, 4.0, 0.0), "C"))
    serial += 1
    rows.append(_atom(serial, "OD1", "ASP", "D", 1, (binder_x + 1.5, 3.5, 0.0), "O"))
    serial += 1
    rows.append(_atom(serial, "CA", "GLY", "D", 2, (binder_x + 4.0, 5.5, 0.0), "C"))
    path.write_text("\n".join(rows) + "\nTER\nEND\n")
    return path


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
