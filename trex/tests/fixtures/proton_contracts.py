"""Fixtures and helpers that ``test_proton_contracts.py`` shares with other test modules."""

from trex.proton.contracts import paired_arms
from trex.tests.fixtures.proton_receipts import mutation_receipt
from trex.proton.structures import read_parent, child_input


def atom(serial, atom, name, chain, res, ins, x):
    return f"ATOM  {serial:5d} {atom:^4s} {name:3s} {chain}{res:4d}{ins}   {x:8.3f}{0.:8.3f}{0.:8.3f}  1.00 20.00           {atom[0]:>2s}"


def output_fixture(tmp_path):
    import json
    from trex.af2_observation import file_sha256
    from trex.identity import digest, molecule_key
    from trex.proton.contracts import arm_key
    root = tmp_path / "outputs"; root.mkdir()
    rows = []; serial = 0
    for chain, res, x in [("A", 334, 0.), ("B", 1, 2.), ("B", 2, 4.)]:
        for name in ("N", "CA", "C", "O", "CB"):
            serial += 1; rows.append(atom(serial, name, "ALA", chain, res, " ", x))
    p = tmp_path / "parent.pdb"; p.write_text("\n".join(rows) + "\nEND\n")
    parent = read_parent(p, "B", "A")
    def put(path, data): path.write_text(json.dumps(data))
    put(root / "request.json", {"parent_pdb": str(p), "parent_sha256": file_sha256(p),
                                "binder_chain": "B", "target_chain": "A", "families": ["H"]})
    (root / "encoded_context.npz").write_bytes(b"test fixture; reader validates content hash only")
    put(root / "context.json", {"parent_sha256": file_sha256(p), "encoded_context_id": "context",
                               "encoded_context_sha256": file_sha256(root / "encoded_context.npz")})
    plan = {"context_hash": "context", "arms": paired_arms(), "family": "H",
            "desired_direction": "low_pH_ON", "center_tokens": {"target": "HIS-P", "alternative": ["HIS-S"]},
            "chosen_site": {"binder_position": 0}, "designable_binder_positions": [1], "canonical_edit_cap": 2}
    group = digest(plan); plan["comparison_group_id"] = group
    folder = root / "H"; folder.mkdir(); put(folder / "center_plan.json", plan)
    paths = []
    for arm in paired_arms():
        key = arm_key(group, arm); d = folder / key; d.mkdir()
        structure = child_input(parent, "B", "HA", d / "child_input.pdb")
        data = {**arm, **structure, **mutation_receipt("AA", "HA", {0: "H"}, [1], cap=2),
                "design_key": key, "comparison_group_id": group, "status": "complete",
                "canonical_sequence": "HA", "molecule_key": molecule_key("HA")}
        put(d / "receipt.json", data); paths.append(d / "receipt.json")
    return root, paths
