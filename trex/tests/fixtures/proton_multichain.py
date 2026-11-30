"""Fixtures and helpers that ``test_proton_multichain.py`` shares with other test modules."""

import json
from trex.af2_observation import file_sha256
from trex.identity import digest, molecule_key
from trex.proton import profiles
from trex.proton.contracts import arm_key, canonical_edit_receipt, paired_arms
from trex.proton.structures import child_input, read_parent


SIDE = {"ALA": ("CB",), "GLY": (), "ASP": ("CB", "CG", "OD1", "OD2"), "LYS": ("CB", "CG", "CD", "CE", "NZ")}


def atom(serial, name, resname, chain, res, x, y, z):
    return (f"ATOM  {serial:5d} {name:^4s} {resname:3s} {chain}{res:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {name[0]:>2s}")


def write_complex(path, residues):
    """residues: (chain, number, resname, (x, y, z)) with complete heavy atoms."""
    rows, serial = [], 0
    for chain, number, resname, (x, y, z) in residues:
        for k, name in enumerate(("N", "CA", "C", "O") + SIDE[resname]):
            serial += 1
            rows.append(atom(serial, name, resname, chain, number, x + .3 * k, y, z))
    path.write_text("\n".join(rows) + "\nEND\n")
    return path


TRIMER = [("A", 1, "ALA", (0., 0., 0.)), ("A", 2, "ASP", (3.8, 0., 0.)),
          ("B", 1, "LYS", (30., 0., 0.)), ("B", 2, "ALA", (33.8, 0., 0.)),
          ("C", 1, "GLY", (60., 0., 0.)), ("C", 2, "ALA", (63.8, 0., 0.)),
          # binder D: residue 1 near chain A only, residue 2 near chain C only, residue 3 far
          ("D", 1, "ALA", (0., 5., 0.)), ("D", 2, "ALA", (60., 5., 0.)), ("D", 3, "GLY", (100., 0., 0.))]


def trimer_outputs(tmp_path, *, over_cap=False, label=None):
    """Native output directory for one trimer H plan with eight arm receipts."""
    from trex.proton.structures import child_input
    root = tmp_path / "outputs"; root.mkdir()
    parent_path = write_complex(tmp_path / "parent.pdb", TRIMER)
    parent = read_parent(parent_path, "D", ("A", "B", "C"))
    modern = profiles.profile(profiles.STRUCTURAL_OFF_PROFILE_ID)
    request = {"parent_pdb": str(parent_path), "parent_sha256": file_sha256(parent_path), "binder_chain": "D",
               "families": ["H"], **profiles.request_fields(modern, ["A", "B", "C"])}
    (root / "request.json").write_text(json.dumps(request))
    (root / "encoded_context.npz").write_bytes(b"fixture")
    (root / "context.json").write_text(json.dumps({"parent_sha256": request["parent_sha256"],
        "encoded_context_id": "context", "encoded_context_sha256": file_sha256(root / "encoded_context.npz")}))
    cap = 1 if over_cap else 2
    plan = {"context_hash": "context", "arms": paired_arms(), "family": "H", "desired_direction": "low_pH_OFF",
            "center_tokens": {"target": "HIS-S", "alternative": ["HIS-P"]},
            "solver_profile_id": profiles.STRUCTURAL_OFF_PROFILE_ID,
            "solver_profile_sha256": profiles.FROZEN_SHA256[profiles.STRUCTURAL_OFF_PROFILE_ID],
            "chosen_site": {"binder_position": 0}, "designable_binder_positions": [1], "canonical_edit_cap": cap}
    group = digest(plan); plan["comparison_group_id"] = group
    folder = root / "H"; folder.mkdir()
    (folder / "center_plan.json").write_text(json.dumps(plan))
    for arm in paired_arms():
        key = arm_key(group, arm); d = folder / key; d.mkdir()
        edits = canonical_edit_receipt("AAG", "HDG", {0: "H"}, [1], cap=cap)
        exceeded = edits.pop("canonical_edit_cap_exceeded")
        data = {**arm, **edits, "design_key": key, "comparison_group_id": group,
                "canonical_sequence": "HDG", "molecule_key": molecule_key("HDG")}
        if exceeded and label != "complete":
            data.update(status="inadmissible", inadmissible_reason="canonical_edit_cap_exceeded")
        else:
            data.update(status="complete", **child_input(parent, "D", "HDG", d / "child_input.pdb"))
        if label == "inadmissible":
            data.update(status="inadmissible", inadmissible_reason="canonical_edit_cap_exceeded")
        (d / "receipt.json").write_text(json.dumps(data))
    return root, folder, group
