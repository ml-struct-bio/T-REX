"""CPU fixture of the native I/O contract; not model performance or GPU qualification."""
import csv
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trex_bindcraft import native
from trex_bindcraft.adapter import create_adapter, definition
from trex.methods.contracts import digest, target_identity, write_json


def pdb(path, target="AGSTL", binder="", start=25):
    from Bio.SeqUtils import seq3
    lines, serial = [], 0
    for chain, sequence, y, first in (("A", target, 0, start), ("B", binder, 12, 1)):
        for i, aa in enumerate(sequence, first):
            for name, dx in (("N", -.8), ("CA", 0), ("C", .8), ("O", 1.2)):
                serial += 1
                lines.append(f"ATOM  {serial:5d} {name:^4s} {seq3(aa).upper():3s} {chain}{i:4d}    "
                             f"{i*3.8+dx:8.3f}{y:8.3f}{0:8.3f}{1.:6.2f}{80.:6.2f}           {name[0]}\n")
        lines.append("TER\n")
    path.write_text("".join(lines) + "END\n")
    return path


def test_settings_and_incremental_collect_of_scored_designs(tmp_path, monkeypatch):
    target = pdb(tmp_path / "target.pdb")
    task = dict(family="bindcraft", candidate_id="fixture", method_provider=definition().provider,
                target_id="toy", target={**target_identity(target, "A"), "file": target.name},
                length_range=[25, 30], hotspots_author=["A27"], hotspots_sequence=["S3"],
                seed=7, count=2, parent=None, protocol={}, protocol_sha256=digest({}),
                runtime={"python": "python", "repo": str(tmp_path / "BindCraft")})
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)
    settings = json.loads((tmp_path / "bindcraft_settings.json").read_text())
    assert settings["target_hotspot_residues"] == "A27" and settings["chains"] == "A"
    assert settings["lengths"] == [25, 30] and settings["number_of_final_designs"] == 2
    assert native.bindcraft_argv(tmp_path, task)[-1].endswith("settings_advanced/default_4stage_multimer.json")

    # Upstream appends a row, then copies its best model; the second copy has not happened yet.
    out = tmp_path / "native"
    for folder in ("Accepted", "Rejected"):
        (out / folder).mkdir(parents=True)
    with (out / "mpnn_design_stats.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Design", "Sequence", "Average_i_pTM", "Average_InterfaceAAs", "AdvancedSettings"])
        writer.writerow(["trex_l25_s1_mpnn1", "L" * 25, "0.81", "{'A': 3}", "default_4stage_multimer"])
        writer.writerow(["trex_l25_s1_mpnn2", "V" * 25, "0.42", "{'A': 1}", "default_4stage_multimer"])
    old = pdb(out / "Rejected" / "trex_l25_s1_mpnn1_model2.pdb", binder="L" * 25)
    os.utime(old, (0, 0))
    native.collect(tmp_path, task)
    marker = json.loads((tmp_path / "completed_0000.json").read_text())
    assert marker["binder_sequence"] == "L" * 25 and not (tmp_path / "completed_0001.json").exists()
    assert marker["metrics"] == {"bindcraft_passed_filters": 0.0, "bindcraft_Average_i_pTM": 0.81}
    assert not (tmp_path / "rejected_outputs.json").exists()

    shutil.copy(pdb(tmp_path / "late.pdb", binder="V" * 25), out / "Accepted" / "trex_l25_s1_mpnn2_model1.pdb")
    write_json(tmp_path / "native_terminal.json", {"returncode": 0})
    native.collect(tmp_path, task)
    assert json.loads((tmp_path / "completed_0001.json").read_text())["metrics"]["bindcraft_passed_filters"] == 1.0

    from trex.methods.adapters import parse_output
    from trex.output_parsers import ParserContext
    records = parse_output(tmp_path, ParserContext("toy", "rb_bindcraft_v1", "fixture", ["fixture"], "bindcraft"))
    assert [r.bins["binder_sequence"] for r in records] == ["L" * 25, "V" * 25]
    assert create_adapter().capability.outputs_diagnostic_only
