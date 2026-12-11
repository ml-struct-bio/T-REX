"""CPU fixture of the native I/O contract; not model performance or GPU qualification."""
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trex_boltzgen import native
from trex_boltzgen.adapter import create_adapter, definition
from trex.methods.contracts import digest, read_protein, target_identity, write_json


def pdb(path, target="AGSTL", binder="", start=101):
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


def test_binding_residues_are_chain_local_and_final_set_is_published(tmp_path, monkeypatch):
    target = pdb(tmp_path / "target.pdb")  # author numbers 101-105
    task = dict(family="boltzgen", candidate_id="fixture", method_provider=definition().provider,
                target_id="toy", target={**target_identity(target, "A"), "file": target.name},
                length_range=[25, 30], hotspots_author=["A105", "A103"], hotspots_sequence=["L5", "S3"],
                seed=7, count=16, parent=None, protocol={}, protocol_sha256=digest({}),
                runtime={"python": str(tmp_path / "bin/python"), "repo": str(tmp_path), "cache": "/cache"})
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)
    spec = (tmp_path / "boltzgen_design.yaml").read_text()
    assert "      id: B\n      sequence: 25..30\n" in spec and "path: target.pdb" in spec
    assert 'binding: "5,3"' in spec  # A105 -> 5th residue, A103 -> 3rd, not author numbers
    argv = native.boltzgen_argv(tmp_path, task)
    assert argv[:2] == [str(tmp_path / "bin/boltzgen"), "run"]
    assert argv[argv.index("--num_designs") + 1] == "16" and argv[argv.index("--budget") + 1] == "4"

    def run(argv, **kwargs):
        from Bio.PDB import MMCIFIO
        final = tmp_path / "native/final_ranked_designs"
        (final / "final_4_designs").mkdir(parents=True)
        io = MMCIFIO(); io.set_structure(read_protein(pdb(tmp_path / "design.pdb", binder="L" * 25)))
        io.save(str(final / "final_4_designs/rank03_design_7.cif"))
        with (final / "final_designs_metrics_4.csv").open("w", newline="") as handle:
            csv.writer(handle).writerows([["id", "final_rank", "file_name", "design_to_target_iptm"],
                                          ["design_7", "3", "design_7.cif", "0.77"]])
        return type("Done", (), {"returncode": 0})()
    monkeypatch.setattr(native.subprocess, "run", run)
    native.run(tmp_path, task)
    marker = json.loads((tmp_path / "completed_0000.json").read_text())
    assert marker["binder_sequence"] == "L" * 25
    assert marker["metrics"] == {"boltzgen_design_to_target_iptm": 0.77}

    from trex.methods.adapters import parse_output
    from trex.output_parsers import ParserContext
    record, = parse_output(tmp_path, ParserContext("toy", "rb_boltzgen_v1", "fixture", ["fixture"], "boltzgen"))
    assert record.bins["binder_sequence"] == "L" * 25
    assert create_adapter().capability.outputs_diagnostic_only
