"""CPU fixtures exercise I/O, not model performance or GPU qualification."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trex_rfdiffusion3 import native
from trex_rfdiffusion3.adapter import create_adapter, definition
from trex.methods.contracts import target_identity, read_protein, complex_identity, write_json, sha256
from trex.methods.contracts import digest


def pdb(path, target="AGSTL", binder=None, target_chain="A", offset=0):
    from Bio.SeqUtils import seq3
    lines, serial = [], 0
    for chain, sequence, y, start in ((target_chain, target, 0, 25), ("Y", binder or "", 12, 1)):
        for i, aa in enumerate(sequence, start):
            for name, dx, element in (("N", -.8, "N"), ("CA", 0, "C"), ("C", .8, "C"), ("O", 1.2, "O")):
                serial += 1
                lines.append(f"ATOM  {serial:5d} {name:^4s} {seq3(aa).upper():3s} {chain}{i:4d}    "
                             f"{i*3.8+dx+offset:8.3f}{y+offset:8.3f}{offset:8.3f}{1.:6.2f}{80.:6.2f}          {element:>2s}\n")
        lines.append("TER\n")
    path.write_text("".join(lines) + "END\n")
    return path


def launch(tmp_path):
    target = pdb(tmp_path / "target.pdb")
    return dict(family="rfdiffusion3", candidate_id="fixture", method_provider=definition().provider,
                target_id="toy", target={**target_identity(target, "A"), "file": target.name},
                length_range=[25, 30], hotspots_author=["A27"], hotspots_sequence=["S3"],
                seed=7, count=1, parent=None, protocol={}, protocol_sha256=digest({}),
                runtime={"python": "python", "checkpoint": "/pinned/rfd3.ckpt", "repo": str(tmp_path), "mpnn_repo": str(tmp_path)})


def test_registration_is_closed_without_runtime(monkeypatch):
    monkeypatch.delenv("TREX_METHODS_RUNTIME", raising=False)
    adapter = create_adapter()
    assert adapter.family == "rfdiffusion3" and adapter.capability.role == "generator"
    assert adapter.capability.outputs_diagnostic_only
    assert adapter.capability.preflight()[0] is False
    assert definition().spec["source_revision"] == "0932f1cb165ae7d413c11b1a7acc04ee31758817"


def test_full_target_contig_hotspots_and_requested_lengths(tmp_path):
    task = launch(tmp_path)
    files = native.prepare(tmp_path, task)
    data = json.loads((tmp_path / "rfd3_input.json").read_text())["binder"]
    assert data["contig"] == "25-30,/0,A25-29"
    assert data["select_fixed_atoms"] == {"A25-29": "ALL"}
    assert data["select_hotspots"] == {"A27": "ALL"}
    assert files["rfd3_input.json"] == sha256(tmp_path / "rfd3_input.json")
    argv = native.rfd3_argv(tmp_path, task)
    assert "diffusion_batch_size=1" in argv and "n_batches=1" in argv
    assert "seed=7" in argv and "prevalidate_inputs=True" in argv
    assert "inference_sampler.step_scale=3" in argv


@pytest.mark.parametrize("count,batch,n_batches", [(8, 8, 1), (16, 8, 2), (12, 6, 2), (13, 1, 13), (3, 3, 1)])
def test_official_engine_batching_keeps_exact_design_count(tmp_path, count, batch, n_batches):
    """The official engine default 8 designs runs as diffusion_batch_size 8 x n_batches 1
    (rfdiffusion3.yaml:20-21); other counts stay exact with batch <= 8."""
    task = launch(tmp_path)
    task["count"] = count
    argv = native.rfd3_argv(tmp_path, task)
    spec = definition().spec["parameters"]["num_samples"]
    assert spec["default"] == 8 and spec["max"] >= 16
    assert f"diffusion_batch_size={batch}" in argv and f"n_batches={n_batches}" in argv
    assert batch * n_batches == count and batch <= 8
    assert "inference_sampler.step_scale=3" in argv
    assert "inference_sampler.gamma_0=0.2" in argv


@pytest.mark.parametrize("preset,expected", [
    ("binder_recommended", ("inference_sampler.step_scale=3", "inference_sampler.gamma_0=0.2")),
    ("step_2p5", ("inference_sampler.step_scale=2.5", "inference_sampler.gamma_0=0.2")),
    ("step_3p5", ("inference_sampler.step_scale=3.5", "inference_sampler.gamma_0=0.2")),
    ("gamma_0p1", ("inference_sampler.step_scale=3", "inference_sampler.gamma_0=0.1")),
    ("gamma_0p3", ("inference_sampler.step_scale=3", "inference_sampler.gamma_0=0.3")),
])
def test_reviewed_sampler_presets_are_single_axis(tmp_path, preset, expected):
    task = launch(tmp_path)
    task["search_parameters"] = {"sampler_preset": preset}
    argv = native.rfd3_argv(tmp_path, task)
    assert all(option in argv for option in expected)


def test_unreviewed_sampler_preset_fails_closed(tmp_path):
    task = launch(tmp_path)
    task["search_parameters"] = {"sampler_preset": "custom"}
    with pytest.raises(ValueError, match="Unreviewed RFdiffusion3 sampler"):
        native.rfd3_argv(tmp_path, task)


@pytest.mark.parametrize("change", ["length", "mapping", "gaps", "extra_chain"])
def test_invalid_inputs_fail_closed(tmp_path, change):
    task = launch(tmp_path)
    if change == "length": task["length_range"] = [10, 251]
    if change == "mapping": task["hotspots_sequence"] = ["H3"]
    if change == "gaps": task["target"]["residue_numbers"][2] += 100
    if change == "extra_chain": pdb(tmp_path / "target.pdb", binder="A"*25)
    with pytest.raises(ValueError): native.prepare(tmp_path, task)


def test_chain_identity_geometry_and_mpnn_replacement(tmp_path):
    original = pdb(tmp_path / "target.pdb")
    generated = pdb(tmp_path / "complex.pdb", binder="A"*25, target_chain="X", offset=5)
    identity = native.check_fixed_target(generated, original, "AGSTL")
    assert identity["target_chain"] == "X" and identity["binder_chain"] == "Y"
    assert identity["fixed_target_ca_rmsd_angstrom"] < .001
    from trex.methods.contracts import canonical_pdb
    norm = tmp_path / "normalized.pdb"
    canonical_pdb(generated, norm, target_identity(original, "A"), "A"*25)
    out = tmp_path / "redesigned.pdb"
    native.replace_binder_sequence(norm, out, "L"*25)
    assert complex_identity(out, "AGSTL", "L"*25)["binder_chain"] == "B"
    assert all(a.name in {"N", "CA", "C", "O"} for a in read_protein(out)["B"].get_atoms())
    bad = pdb(tmp_path / "bad.pdb", target="AGATL", binder="A"*25)
    with pytest.raises(ValueError): native.check_fixed_target(bad, original, "AGSTL")
    from Bio.PDB import PDBIO
    shifted = read_protein(generated)
    shifted["X"][27]["CA"].coord += [2.0, 0.0, 0.0]
    io = PDBIO(); io.set_structure(shifted)
    shifted_path = tmp_path / "shifted.pdb"; io.save(str(shifted_path))
    with pytest.raises(ValueError, match="backbone geometry"):
        native.check_fixed_target(shifted_path, original, "AGSTL")


def test_mpnn_never_uses_reference_sequence_or_wrong_length(tmp_path):
    path = tmp_path / "seq.fa"
    path.write_text(">native\n" + "A"*25 + "\n>T=0.1, sample=1\n" + "L"*25 + "\n")
    assert native.mpnn_sequence(path, "AGSTL", 25) == "L"*25
    with pytest.raises(ValueError): native.mpnn_sequence(path, "AGSTL", 26)
    path.write_text(">native\n" + "A"*25 + "\n")
    with pytest.raises(ValueError): native.mpnn_sequence(path, "AGSTL", 25)


def test_fixture_pipeline_publishes_mpnn_sequence_and_native_geometry_only(tmp_path, monkeypatch):
    task = launch(tmp_path)
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        if "rfd3.cli" in argv:
            from Bio.PDB import MMCIFIO
            source = pdb(tmp_path / "fake.pdb", binder="A"*25)
            io = MMCIFIO(); io.set_structure(read_protein(source))
            cif = tmp_path / "fake.cif"; io.save(str(cif))
            (tmp_path / "native").mkdir()
            with gzip.open(tmp_path / "native/design.cif.gz", "wb") as stream: stream.write(cif.read_bytes())
            write_json(tmp_path / "native/design.json", {"metrics": {"n_chainbreaks": 0, "max_ca_deviation": .02}})
        else:
            seqs = Path(argv[argv.index("--out_folder")+1]) / "seqs"; seqs.mkdir(parents=True)
            (seqs / "backbone_0.fa").write_text(">native\n" + "A"*25 + "\n>T=0.1, sample=1\n" + "L"*25 + "\n")
    monkeypatch.setattr(native.subprocess, "run", run)
    native.run(tmp_path, task)
    marker = json.loads((tmp_path / "completed_0000.json").read_text())
    assert marker["binder_sequence"] == "L"*25
    assert set(marker["metrics"]) == {"rfdiffusion3_n_chainbreaks", "rfdiffusion3_max_ca_deviation",
                                      "rfdiffusion3_fixed_target_ca_rmsd_angstrom",
                                      "rfdiffusion3_fixed_target_ca_max_displacement_angstrom"}
    assert "--pdb_path_chains" in calls[1] and "B" in calls[1]
    report = json.loads((tmp_path / marker["assessment"]).read_text())
    assert report["sequence_design_completed"] is True
    assert report["downstream_assessments_pending"] == ["canonical_AF2"]
    from types import SimpleNamespace
    from trex.methods.adapters import parse_output
    from trex.output_parsers import ParserContext
    from trex.execution.score_conversion_scheduling import result_requires_score_conversion
    context = ParserContext("toy", "rb_rfdiffusion3_v1", "fixture", ["fixture"], "rfdiffusion3")
    record, = parse_output(tmp_path, context)
    assert record.bins["output_chain_identity"] == "verified"
    assert not hasattr(record, "panel_ready") and not hasattr(record, 'metrics_calibrated')
    lookup = SimpleNamespace(get=lambda family: create_adapter().capability)
    assert result_requires_score_conversion("rfdiffusion3", record, capability_registry=lookup)
