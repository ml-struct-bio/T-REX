"""Trimer context: all target chains fixed, binder-only design, byte-preserved targets."""
import json

import pytest

from trex.af2_observation import file_sha256
from trex.identity import digest, molecule_key
from trex.proton import profiles
from trex.proton.contracts import arm_key, canonical_edit_receipt, paired_arms
from trex.tests.fixtures.proton_receipts import mutation_receipt
from trex.proton.structures import child_input, interface_candidates, read_parent, reindex_parent

from trex.tests.fixtures.proton_multichain import SIDE, atom, write_complex, TRIMER, trimer_outputs  # noqa: F401


def test_trimer_parent_reads_all_target_chains_and_rejects_others(tmp_path):
    path = write_complex(tmp_path / "trimer.pdb", TRIMER)
    parent = read_parent(path, "D", ("A", "B", "C"))
    assert list(parent["chains"]) == ["D", "A", "B", "C"]
    assert parent["sequences"] == {"D": "AAG", "A": "AD", "B": "KA", "C": "GA"}
    with pytest.raises(ValueError, match="unexpected chain"):
        read_parent(path, "D", ("A", "B"))  # chain C is not silently dropped
    with pytest.raises(ValueError, match="distinct"):
        read_parent(path, "A", ("A", "B", "C"))
    with pytest.raises(ValueError, match="distinct"):
        read_parent(path, "D", ("A", "A", "C"))
    mapping = reindex_parent(parent, tmp_path / "native.pdb")
    by_chain = {}
    for m in mapping["mapping"]:
        by_chain.setdefault(m["native_chain"], []).append((m["native_res_id"], m["original"]["residue_number"]))
    assert by_chain == {"D": [(1, 1), (2, 2), (3, 3)], "A": [(1, 1), (2, 2)], "B": [(1, 1), (2, 2)],
                        "C": [(1, 1), (2, 2)]}


def test_interface_centers_use_every_target_chain_with_profile_counterdirection(tmp_path):
    parent = read_parent(write_complex(tmp_path / "trimer.pdb", TRIMER), "D", ("A", "B", "C"))
    modern = profiles.profile(profiles.STRUCTURAL_OFF_PROFILE_ID)
    rows = interface_candidates(parent, "D", ("A", "B", "C"),
                                counterdirection_atoms=modern["counterdirection_partner_atoms"],
                                counterdirection_label=modern["counterdirection_label"])
    assert [r["binder_position"] for r in rows] == [0, 1]  # chain-C contact counted; far residue excluded
    assert rows[1]["minimum_target_ca_distance_by_chain_A"]["C"] == pytest.approx(5.)
    assert rows[0]["counterdirection_risk"]["ca_to_target_DE_carboxylate_atom_distance_A"] is not None
    # Single-chain target-frame entries keep their established layout exactly.
    single = read_parent(write_complex(tmp_path / "single.pdb", TRIMER[:2] + [("D", 1, "ALA", (0., 5., 0.))]),
                         "D", "A")
    entry = interface_candidates(single, "D", "A")[0]
    assert set(entry) == {"binder_position", "native_res_id", "minimum_target_ca_distance_A",
                          "interface_definition", "counterdirection_risk"}
    assert "ca_to_target_KR_charged_atom_distance_A" in entry["counterdirection_risk"]


def test_child_input_preserves_all_target_chains_byte_for_byte(tmp_path):
    path = write_complex(tmp_path / "trimer.pdb", TRIMER)
    parent = read_parent(path, "D", ("A", "B", "C"))
    receipt = child_input(parent, "D", "HDG", tmp_path / "child.pdb")
    child = read_parent(tmp_path / "child.pdb", "D", ("A", "B", "C"), require_sidechains=False)
    assert child["sequences"] == {"D": "HDG", "A": "AD", "B": "KA", "C": "GA"}
    target_lines = [l for l in path.read_text().splitlines() if l.startswith("ATOM") and l[21] != "D"]
    assert [l for l in (tmp_path / "child.pdb").read_text().splitlines()
            if l.startswith("ATOM") and l[21] != "D"] == target_lines
    assert receipt["target_atom_records_sha256"] == digest(target_lines)
    assert receipt["structure_kind"] == "sequence_threaded_parent_backbone_not_prediction"


def test_outputs_reader_checks_every_target_chain(tmp_path):
    from trex.proton.outputs import read_outputs
    root, folder, group = trimer_outputs(tmp_path)
    result = read_outputs(root)
    assert result["solver_profile"] == profiles.STRUCTURAL_OFF_PROFILE_ID
    assert len(result["endpoints"]) == 8 and result["groups"][0]["paired_native_complete"]
    child = folder / arm_key(group, paired_arms()[0]) / "child_input.pdb"
    lines = child.read_text().splitlines()
    index = next(i for i, l in enumerate(lines) if l.startswith("ATOM") and l[21] == "B")
    lines[index] = lines[index][:30] + f"{99.:8.3f}" + lines[index][38:]
    child.write_text("\n".join(lines) + "\n")
    receipt_path = child.parent / "receipt.json"
    receipt = json.loads(receipt_path.read_text()); receipt["input_sha256"] = file_sha256(child)
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="frozen backbone/target coordinates"):
        read_outputs(root)


def test_reader_rejects_plan_from_the_other_direction(tmp_path):
    from trex.proton.outputs import read_outputs
    root, folder, group = trimer_outputs(tmp_path)
    request = json.loads((root / "request.json").read_text())
    request.pop("target_chains"); request.pop("solver_profile"); request.pop("solver_profile_sha256")
    request["target_chain"] = "A"
    (root / "request.json").write_text(json.dumps(request))
    with pytest.raises(ValueError):
        read_outputs(root)  # a single-chain request cannot read a trimer/plan


def test_over_cap_arm_is_inadmissible_with_sequence_and_edits_kept(tmp_path):
    from trex.proton.outputs import read_outputs
    root, folder, group = trimer_outputs(tmp_path, over_cap=True)
    result = read_outputs(root)
    assert result["endpoints"] == [] and len(result["inadmissible_endpoints"]) == 8
    arm = result["groups"][0]["arms"][0]
    assert arm["status"] == "inadmissible" and arm["canonical_sequence"] == "HDG"
    assert arm["canonical_edit_count"] == 2
    assert result["groups"][0]["paired_native_terminal"] and not result["groups"][0]["paired_native_complete"]
    with pytest.raises(ValueError, match="cap"):
        mutation_receipt("AAG", "HDG", {0: "H"}, [1], cap=1)  # admissible-only API still raises


@pytest.mark.parametrize("label,match", [("complete", "Over-cap output was labelled complete"),
                                         ("inadmissible", "Inadmissible label differs")])
def test_inadmissible_label_must_match_canonical_accounting(tmp_path, label, match):
    from trex.proton.outputs import read_outputs
    root, _, _ = trimer_outputs(tmp_path, over_cap=(label == "complete"), label=label)
    with pytest.raises(ValueError, match=match):
        read_outputs(root)


def test_outside_mask_edit_is_a_contract_failure_not_inadmissible():
    with pytest.raises(ValueError, match="mask"):
        canonical_edit_receipt("AAG", "HAD", {0: "H"}, [1], cap=20)
    with pytest.raises(ValueError, match="pinned"):
        canonical_edit_receipt("AAG", "AAG", {0: "H"}, [1], cap=20)
