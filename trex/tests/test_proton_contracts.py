from itertools import product
from pathlib import Path

import numpy as np
import pytest

from trex.proton.contracts import paired_arms
from trex.tests.fixtures.proton_receipts import mutation_receipt
from trex.proton.scores import Center, DirectedPotts
from trex.proton.structures import read_parent, reindex_parent, child_input, interface_candidates


def brute(h, edges, j, seq):
    return sum(float(h[i, a]) for i, a in enumerate(seq)) + sum(
        float(j[k, seq[a], seq[b]]) for k, (a, b) in enumerate(edges))


@pytest.mark.parametrize("seed", range(9))
def test_directed_incoming_reciprocal_and_boundary_accounting(seed):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(5, 4))
    # Includes incoming-only, outgoing-only and reciprocal pairs, plus center-center.
    edges = np.array([(0, 1), (1, 0), (2, 0), (0, 3), (3, 4), (1, 4)])
    j = rng.normal(size=(len(edges), 4, 4))
    model = DirectedPotts(h, edges, j)
    s = np.array([0, 1, 2, 3, 0])
    assert model.hamiltonian(s) == pytest.approx(brute(h, edges, j, s))
    for center in (0, 1, 2):
        parts = model.conditional_parts(s, center, [0, 1, 2])
        conditional = sum(parts.values())
        for a in range(4):
            t = s.copy(); t[center] = a
            assert conditional[a] - conditional[s[center]] == pytest.approx(
                brute(h, edges, j, t) - brute(h, edges, j, s), abs=1e-12)
    for a, b in product(range(4), repeat=2):
        t = s.copy(); t[1], t[2] = a, b
        assert model.stability(t, [1, 2]) - model.stability(s, [1, 2]) == pytest.approx(
            brute(h, edges, j, t) - brute(h, edges, j, s), abs=1e-12)
    cs = [Center(0, 0, (1, 2)), Center(1, 1, (3,))]
    score = model.selective(s, cs, [0, 1, 2])
    expected = 0
    for c in cs:
        alternatives = []
        for a in c.alternatives:
            t = s.copy(); t[c.position] = a
            alternatives.append(brute(h, edges, j, t))
        expected += brute(h, edges, j, s) - np.mean(alternatives)
    assert score["selective_energy"] == pytest.approx(expected)
    assert sum(score["interface_linkage_diagnostic"].values()) == pytest.approx(expected)
    # Conditional sum and a simultaneous two-center H contrast are distinct quantities.
    t = s.copy(); t[0], t[1] = 1, 3
    one_alt = model.selective(s, [Center(0, 0, (1,)), Center(1, 1, (3,))], [0, 1, 2])
    assert not np.isclose(one_alt["selective_energy"], model.hamiltonian(s) - model.hamiltonian(t))


def test_native_self_slot_and_invalid_edges():
    ix = np.array([[0, 1], [1, 0]])
    table = np.arange(2 * 2 * 3 * 3).reshape(1, 2, 2, 3, 3).astype(float)
    model = DirectedPotts.from_native(table, ix[None])
    assert model.hamiltonian([1, 2]) == table[0, 0, 0, 1, 1] + table[0, 1, 0, 2, 2] + table[0, 0, 1, 1, 2] + table[0, 1, 1, 2, 1]
    with pytest.raises(ValueError, match="self slot"):
        DirectedPotts.from_native(table, ix[:, ::-1])
    with pytest.raises(ValueError, match="Duplicate"):
        DirectedPotts(np.zeros((2, 3)), [[0, 1], [0, 1]], np.zeros((2, 3, 3)))
    with pytest.raises(ValueError, match="Nonfinite"):
        DirectedPotts([[0, np.nan]], np.empty((0, 2), dtype=int), np.empty((0, 2, 2)))


def test_final_sequence_mask_includes_introduced_acid_excludes_removed_acid():
    tokens = ["A", "D", "D", "E", "E", "H", "H"]
    t2i = {"ASP-P": 1, "ASP-D": 2, "GLU-P": 3, "GLU-D": 4, "HIS-P": 5, "HIS-S": 6}
    h = np.arange(21).reshape(3, 7)
    model = DirectedPotts(h, np.empty((0, 2), dtype=int), np.empty((0, 7, 7)))
    # Final sequence A-D-H. The old input might have been D-A-H; it is never consulted.
    result = model.final_sequence_protonation_gap([0, 1, 5], [0, 1], tokens, t2i)
    assert result["titratable_positions"] == [1]
    assert result["final_sequence_binder_protonation_dH"] == -1


def test_center_inclusive_cap_and_masks():
    p = "A" * 30
    child = "HD" + "E" * 19 + "A" * 9
    with pytest.raises(ValueError, match="cap"):
        mutation_receipt(p, child, {0: "H", 1: "D"}, list(range(2, 21)))
    r = mutation_receipt(p, "HD" + "E" * 18 + "A" * 10, {0: "H", 1: "D"}, list(range(2, 20)))
    assert r["canonical_edit_count"] == 20 and r["center_introduction_edits"] == 2
    with pytest.raises(ValueError, match="overlap"):
        mutation_receipt("HA", "HD", {0: "H"}, [0, 1])
    with pytest.raises(ValueError, match="cap"):
        mutation_receipt("AA", "HA", {0: "H"}, [], cap=0)
    assert mutation_receipt("HA", "HA", {0: "H"}, [], cap=0)["canonical_edit_count"] == 0
    assert len(paired_arms()) == 8


from trex.tests.fixtures.proton_contracts import atom, output_fixture  # noqa: F401


def test_insertion_mapping_target_and_child_reference(tmp_path):
    rows = []
    serial = 0
    for chain, res, ins, x in [("A", 334, " ", 0.), ("B", 7, " ", 2.), ("B", 7, "A", 4.)]:
        for name in ("N", "CA", "C", "O", "CB"):
            serial += 1; rows.append(atom(serial, name, "ALA", chain, res, ins, x))
    path = tmp_path / "parent.pdb"; path.write_text("\n".join(rows) + "\nEND\n")
    parent = read_parent(path, "B", "A")
    mapping = reindex_parent(parent, tmp_path / "native.pdb")
    bm = [r for r in mapping["mapping"] if r["native_chain"] == "B"]
    assert [r["native_res_id"] for r in bm] == [1, 2]
    assert bm[-1]["original"]["insertion_code"] == "A"
    output = tmp_path / "child.pdb"
    receipt = child_input(parent, "B", "HE", output)
    assert receipt["metric_reference_sha256"] == parent["sha256"]
    assert output.read_text().count(" CB ") == 1  # target CB only
    child = read_parent(output, "B", "A", require_sidechains=False)
    assert child["sequences"] == {"B": "HE", "A": "A"}
    assert child["chains"]["B"][-1]["key"] == ("B", 7, "A")
    assert len(interface_candidates(parent, "B", "A")) == 2
    with pytest.raises(ValueError, match="Incomplete heavy"):
        read_parent(output, "B", "A")


def test_output_reader_keeps_eight_duplicate_hypotheses_and_missing_arm(tmp_path):
    from trex.proton.outputs import read_outputs
    root, paths = output_fixture(tmp_path)
    result = read_outputs(root)
    assert len(result["endpoints"]) == 8 and result["canonical_unique"] == 1
    assert result["groups"][0]["paired_native_complete"] and not result["groups"][0]["paired_canonical_evaluation_complete"]
    paths[0].unlink()
    result = read_outputs(root)
    assert len(result["endpoints"]) == 7 and not result["groups"][0]["paired_native_complete"]
    assert result["groups"][0]["arms"][0]["reason"] == "missing_arm_receipt"


def test_output_reader_rejects_wrong_group_and_reference(tmp_path):
    import json
    from trex.proton.outputs import read_outputs
    root, paths = output_fixture(tmp_path)
    data = json.loads(paths[0].read_text()); original = dict(data)
    data["comparison_group_id"] = "different_parent"
    paths[0].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="wrong group"):
        read_outputs(root)
    data = original; data["metric_reference_sha256"] = "child_prediction_hash"
    paths[0].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="reference"):
        read_outputs(root)
