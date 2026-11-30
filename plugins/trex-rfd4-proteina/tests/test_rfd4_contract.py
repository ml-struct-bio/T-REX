"""CPU fixtures exercise I/O, not model performance or GPU qualification."""
import json
import os
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trex_rfd4_proteina import native
from trex_rfd4_proteina.adapter import create_adapter, definition
from trex.methods.contracts import digest, read_protein, sha256, target_identity, write_json

# Ideal-geometry side chains are not needed: names and approximate positions suffice for the
# atom-selection rules (SASA uses the coordinates only to rank atoms within one residue).
SIDECHAINS = {
    "ALA": ["CB"], "GLY": [], "SER": ["CB", "OG"], "LEU": ["CB", "CG", "CD1", "CD2"],
    "TYR": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"], "MET": ["CB", "CG", "SD", "CE"],
    "LYS": ["CB", "CG", "CD", "CE", "NZ"], "PRO": ["CB", "CG", "CD"],
}
ONE = {"A": "ALA", "G": "GLY", "S": "SER", "L": "LEU", "Y": "TYR", "M": "MET", "K": "LYS", "P": "PRO"}


def pdb(path, chains=(("A", "AGSYLMKP", 25),), binder=None, binder_chain="Y", offset=0.0,
        truncate=(), extra_lines=()):
    """chains: (chain, sequence, first author number). CA spacing 3.8 A along x."""
    lines, serial = [], 0

    def atom(name, resname, chain, number, x, y, z, element):
        nonlocal serial
        serial += 1
        lines.append(f"ATOM  {serial:5d} {name:^4s} {resname:3s} {chain}{number:4d}    "
                     f"{x + offset:8.3f}{y + offset:8.3f}{z + offset:8.3f}{1.:6.2f}{80.:6.2f}          {element:>2s}\n")

    entries = list(chains) + ([(binder_chain, binder, 1)] if binder else [])
    for c_index, (chain, sequence, start) in enumerate(entries):
        y0 = 12.0 * c_index
        for i, aa in enumerate(sequence):
            resname, number, x = ONE[aa], start + i, i * 3.8
            for name, dx, element in (("N", -.8, "N"), ("CA", 0, "C"), ("C", .8, "C"), ("O", 1.2, "O")):
                atom(name, resname, chain, number, x + dx, y0, 0.0, element)
            side = [] if (chain, number) in truncate else SIDECHAINS[resname]
            if (chain, number) in truncate and resname != "GLY":
                side = ["CB"]
            for k, name in enumerate(side):
                atom(name, resname, chain, number, x, y0 + 1.5 * (k + 1), 0.0, name[0])
        lines.append("TER\n")
    lines.extend(extra_lines)
    path.write_text("".join(lines) + "END\n")
    return path


def launch(tmp_path, hotspots=("A28",), chains="A", rule=None, count=8):
    import yaml
    baselines = {"low": [[10,4],[10,3],[10,2],[30,1]],
                 "medium": [[5,6],[10,5],[5,4],[10,3],[20,2],[10,1]],
                 "high": [[10,9],[10,8],[10,5],[20,3],[10,2]]}
    for preset, bands in baselines.items():
        for shape, schedule in [("front_loaded", bands),
                                ("flat", [[60, sum(w*d for w,d in bands)//60]])]:
            path = tmp_path / "configs/recycle_strategy" / preset / (shape+".yaml")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump({"n_recycle_schedule":schedule}))
    target = tmp_path / "target.pdb"
    if not target.exists():
        pdb(target)
    identity = target_identity(target, chains)
    from trex.methods.contracts import translate_hotspots
    task = dict(family="rfd4_proteina", candidate_id="fixture", method_provider=definition().provider,
                target_id="toy", target={**identity, "file": target.name},
                length_range=[50, 120], hotspots_author=list(hotspots),
                hotspots_sequence=translate_hotspots(list(hotspots), identity),
                seed=7, count=count, parent=None, protocol={}, protocol_sha256=digest({}),
                runtime={"python": "/pinned/rfd4/.venv/bin/python", "repo": str(tmp_path),
                         "model_bundle": "/pinned/bundle", "hf_revision": "a" * 40,
                         "compile_cache_blob": "/pinned/cache/rfd4"})
    if rule:
        task["search_parameters"] = {"hotspot_atoms": rule}
    return task


@pytest.fixture
def no_convert(monkeypatch):
    """Stand in for the RFD4-runtime CIF writer (tested on real targets in the RFD4 venv)."""
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        from types import SimpleNamespace
        model = read_protein(argv[3])
        counts = {c: sum(1 for r in model[c] if r.id[0] == " ") for c in argv[5].split(",")}
        Path(argv[4]).write_text("data_fake\n")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"atoms": 0, "residues": counts}) + "\n",
                               stderr="")
    monkeypatch.setattr(native.subprocess, "run", run)
    return calls


def test_registration_is_closed_without_runtime(monkeypatch):
    monkeypatch.delenv("TREX_METHODS_RUNTIME", raising=False)
    adapter = create_adapter()
    assert adapter.family == "rfd4_proteina" and adapter.capability.role == "generator"
    assert adapter.capability.outputs_diagnostic_only
    assert adapter.capability.preflight()[0] is False
    spec = definition().spec
    assert spec["source_revision"] == "bc004fe61811225b83ef5a815963dfed47dd3639"
    assert spec["length_range"] == [10, 250]
    assert spec["parameters"]["num_samples"]["default"] == 8
    assert spec["parameters"]["recycle_preset"]["default"] == "medium"
    assert spec["parameters"]["hotspot_atoms"]["default"] == "exposed_sidechain"
    assert spec["execution"]["hard_ceiling_seconds"] == 86400


def test_spec_follows_upstream_binder_recipe(tmp_path, no_convert):
    task = launch(tmp_path)
    files = native.prepare(tmp_path, task)
    assert set(files) == {"rfd4_target.cif", "rfd4_input.json", "rfd4_hotspots.json", "rfd4_sampling.json"}
    assert files["rfd4_input.json"] == sha256(tmp_path / "rfd4_input.json")
    spec = json.loads((tmp_path / "rfd4_input.json").read_text())
    assert list(spec) == ["binder"]
    spec = spec["binder"]
    assert spec["input"] == str((tmp_path / "rfd4_target.cif").resolve())
    assert spec["contig"] == "50-120, /0, A1-8"
    assert spec["conditions"]["C_CRDGRP"] == {"1": [{"select": "sel('A/*/*/[N,CA,C,O]')"}]}
    assert spec["conditions"]["C_SEQ"] == {"true": [{"select": "sel('A')"}]}
    # A28 is the 4th residue (TYR): label 4; most exposed side-chain atom of the fixture.
    (hot,) = spec["conditions"]["C_HOT"]["true"]
    assert hot["select"].startswith("sel('A/*/4/[") and hot["select"].count(",") == 0
    argv = no_convert[0]
    assert argv[:2] == ["/pinned/rfd4/.venv/bin/python", "-I"] and argv[2].endswith("write_target_cif.py")
    assert argv[5] == "A"


def test_verified_target_conversion_is_reused_across_launches(tmp_path, no_convert):
    def prepare(name, *, chains="A,B", offset=0.0, environment="a", hotspots=()):
        out = tmp_path / name
        out.mkdir()
        pdb(out / "target.pdb", chains=tuple((c, "AGSY", 25) for c in chains.split(",")), offset=offset)
        task = launch(out, chains=chains, hotspots=hotspots)
        task["protocol"]["environment_sha256"] = environment * 64
        native.prepare(out, task)
        return out

    first = prepare("first")
    (first / "rfd4_target.cif").unlink()
    second = prepare("second", hotspots=("B28",))
    assert len(no_convert) == 1
    assert (second / "rfd4_target.cif").is_file()
    assert json.loads((second / "rfd4_hotspots.json").read_text())["selections"][0]["chain"] == "B"
    prepare("changed-environment", environment="b")
    prepare("changed-coordinates", environment="b", offset=0.5)
    prepare("changed-chains", chains="B,A", environment="b", offset=0.5)
    assert len(no_convert) == 4


def test_multichain_contig_and_one_coordinate_group(tmp_path, no_convert):
    pdb(tmp_path / "target.pdb", chains=(("A", "AGSY", 10), ("B", "LMKP", 370)))
    task = launch(tmp_path, hotspots=("A12", "B371"), chains="A,B")
    native.prepare(tmp_path, task)
    spec = json.loads((tmp_path / "rfd4_input.json").read_text())["binder"]
    assert spec["contig"] == "50-120, /0, A1-4, /0, B1-4"
    assert spec["conditions"]["C_CRDGRP"] == {"1": [{"select": "sel('A/*/*/[N,CA,C,O]')"},
                                                    {"select": "sel('B/*/*/[N,CA,C,O]')"}]}
    selections = [h["select"] for h in spec["conditions"]["C_HOT"]["true"]]
    # Author A12 -> label 3 (SER), author B371 -> label 2 (MET): numbering starts at 370.
    assert selections[0].startswith("sel('A/*/3/[") and selections[1].startswith("sel('B/*/2/[")


def test_no_hotspots_means_no_c_hot(tmp_path, no_convert):
    native.prepare(tmp_path, launch(tmp_path, hotspots=()))
    assert "C_HOT" not in json.loads((tmp_path / "rfd4_input.json").read_text())["binder"]["conditions"]


@pytest.mark.parametrize("resname,rule,expected", [
    ("TYR", "terminal_sidechain", ["OH"]), ("MET", "terminal_sidechain", ["CE"]),
    ("LYS", "terminal_sidechain", ["NZ"]), ("LEU", "terminal_sidechain", ["CD1", "CD2"]),
    ("PRO", "terminal_sidechain", ["CD"]), ("ALA", "terminal_sidechain", ["CB"]),
    ("GLY", "terminal_sidechain", ["CA"]), ("GLY", "exposed_sidechain", ["CA"]),
    ("SER", "whole_residue", ["C", "CA", "CB", "N", "O", "OG"]),
])
def test_hotspot_atom_rules(tmp_path, resname, rule, expected):
    letter = {v: k for k, v in ONE.items()}[resname]
    pdb(tmp_path / "target.pdb", chains=(("A", "AA" + letter + "AA", 1),))
    model = read_protein(tmp_path / "target.pdb")
    target = target_identity(tmp_path / "target.pdb", "A")
    (chosen,), truncated = native.hotspot_atoms(model, target, ["A3"], rule)
    assert chosen["atoms"] == expected and chosen["label_seq_id"] == 3 and truncated == []


def test_exposed_rule_picks_the_most_exposed_present_sidechain_atom(tmp_path):
    pdb(tmp_path / "target.pdb", chains=(("A", "AAYAA", 1),))
    model = read_protein(tmp_path / "target.pdb")
    target = target_identity(tmp_path / "target.pdb", "A")
    (chosen,), _ = native.hotspot_atoms(model, target, ["A3"], "exposed_sidechain")
    sasa = native._sasa(read_protein(tmp_path / "target.pdb"), ["A"])
    side = {name: sasa[("A", 3, name)] for name in SIDECHAINS["TYR"]}
    best = max(side.values())
    assert len(set(side.values())) > 1  # the fixture really distinguishes atoms
    assert chosen["atoms"] == [min(n for n, v in side.items() if v == best)]


def test_truncated_hotspot_uses_present_atoms_and_is_recorded(tmp_path, no_convert):
    pdb(tmp_path / "target.pdb", chains=(("A", "AGSYLMKP", 25),), truncate={("A", 31)})  # LYS -> CB only
    for rule, expected in (("terminal_sidechain", ["CB"]), ("exposed_sidechain", ["CB"]),
                           ("whole_residue", ["C", "CA", "CB", "N", "O"])):
        sub = tmp_path / rule
        sub.mkdir()
        (sub / "target.pdb").write_bytes((tmp_path / "target.pdb").read_bytes())
        task = launch(sub, hotspots=("A31",), rule=rule)
        native.prepare(sub, task)
        info = json.loads((sub / "rfd4_hotspots.json").read_text())
        assert info["hotspot_from_truncated_residue"] == ["A31"]
        assert info["selections"][0]["atoms"] == expected
        assert info["target_incomplete_residues"] == ["A31"]


def test_tokens_and_training_crop_flag(tmp_path, no_convert):
    task = launch(tmp_path)
    native.prepare(tmp_path, task)
    info = json.loads((tmp_path / "rfd4_hotspots.json").read_text())
    assert info["total_tokens"] == 8 + 120 and info["beyond_training_crop"] is False
    assert native.total_tokens(task) == 128


@pytest.mark.parametrize("change,message", [
    ("gap_numbering", "complete contiguous map"), ("mapping", "hotspot mapping"),
    ("extra_chain", "unselected or reordered"), ("chain_break", "Chain break"),
    ("nonstandard", "Non-standard target residue|Unknown residue"), ("too_many_tokens", "tokens"),
    ("rule", "hotspot_atoms"), ("preset", "recycle_preset")])
def test_invalid_inputs_fail_closed(tmp_path, no_convert, change, message):
    task = launch(tmp_path)
    if change == "gap_numbering":
        task["target"]["residue_numbers"][2] += 100
    if change == "mapping":
        task["hotspots_sequence"] = ["H3"]
    if change == "extra_chain":
        pdb(tmp_path / "target.pdb", binder="A" * 25)
    if change == "chain_break":
        text = (tmp_path / "target.pdb").read_text().splitlines(keepends=True)
        moved = [l[:30] + f"{float(l[30:38]) + 20.0:8.3f}" + l[38:]
                 if l.startswith("ATOM") and int(l[22:26]) >= 29 else l for l in text]
        (tmp_path / "target.pdb").write_text("".join(moved))
    if change == "nonstandard":
        text = (tmp_path / "target.pdb").read_text().replace("MET A  30", "MSE A  30")
        (tmp_path / "target.pdb").write_text(text)
    if change == "too_many_tokens":
        task["target"]["sequence"] = "A" * 1000
        task["target"]["residue_numbers"] = list(range(1, 1001))
        task["hotspots_author"], task["hotspots_sequence"] = [], []
    if change == "rule":
        task["search_parameters"] = {"hotspot_atoms": "custom"}
    if change == "preset":
        task["search_parameters"] = {"recycle_preset": "extreme"}
    with pytest.raises(ValueError, match=message):
        native.prepare(tmp_path, task)


@pytest.mark.parametrize("count,tokens,batch", [(1, 200, 1), (8, 200, 8), (12, 200, 6), (64, 200, 8),
                                                (13, 200, 1), (8, 385, 1), (8, 384, 8)])
def test_batch_is_exact_and_token_capped(count, tokens, batch):
    assert native.batch_size(count, tokens) == batch and count % batch == 0


@pytest.mark.parametrize("preset,strategy", [("medium", "medium/front_loaded"), ("low", "low/front_loaded"),
                                             ("high", "high/front_loaded")])
def test_argv_is_exact(tmp_path, preset, strategy):
    task = launch(tmp_path)
    task["search_parameters"] = {"recycle_preset": preset}
    argv = native.rfd4_argv(tmp_path, task)
    assert argv == ["/pinned/rfd4/.venv/bin/rfd4-generate", f"inputs={tmp_path / 'rfd4_input.json'}",
                    f"out_dir={tmp_path / 'native'}", "hf_ckpt_path=/pinned/bundle", "hf_ckpt_revision=null",
                    f"recycle_strategy={strategy}", "generation.args.nsteps=60",
                    "generation.n_recycle_schedule="+json.dumps(native.sampling_settings(task)["n_recycle_schedule"],separators=(",",":")),
                    "generation.model.bb_ca.simulation_step_params.tsr_k=16",
                    "generation.model.local_latents.simulation_step_params.tsr_k=4", "num_replicates=8", "batch_size=8", "seed=7",
                    "prevalidate_inputs=true", "skip_existing=false", "~metrics", "compress_outputs=false",
                    f"hydra.run.dir={tmp_path / 'hydra'}"]


@pytest.mark.parametrize("seed", [True, 7.0, "7"])
def test_seed_must_be_plain_int(tmp_path, seed):
    task = launch(tmp_path)
    task["seed"] = seed
    with pytest.raises(ValueError, match="seed"):
        native.rfd4_argv(tmp_path, task)


def _generated(path, binder="L" * 60, rotate=False, perturb=0.0, extra_chain=None):
    """A generated complex: target chain A as given (optionally rotated 90 deg about z), binder chain B."""
    source = pdb(path.with_suffix(".pdb"), binder=binder, binder_chain="B")
    from Bio.PDB.mmcifio import MMCIFIO
    import numpy as np
    model = read_protein(source)
    if rotate:
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        for atom in model.get_atoms():
            atom.set_coord(atom.coord @ rot.T + np.array([5.0, -3.0, 2.0]))
    if perturb:
        model["A"][27]["CA"].coord = model["A"][27]["CA"].coord + np.array([perturb, 0.0, 0.0])
    io = MMCIFIO()
    io.set_structure(model)
    io.save(str(path))
    return path


def _sample(root, index, **kwargs):
    folder = root / "native" / "inference_samples" / f"binder_{index}"
    folder.mkdir(parents=True, exist_ok=True)
    return _generated(folder / f"binder_{index}_generated.cif", **kwargs)


def test_design_index_comes_from_the_file_name(tmp_path):
    for index in (0, 2, 10):
        _sample(tmp_path, index)
    assert sorted(native.design_files(tmp_path, 11)) == [0, 2, 10]
    with pytest.raises(ValueError, match="outside the launch"):
        native.design_files(tmp_path, 10)
    (tmp_path / "native" / "inference_samples" / "other_0").mkdir()
    with pytest.raises(ValueError, match="Unexpected"):
        native.design_files(tmp_path, 11)


def test_framing_is_rigid_and_recovers_drift(tmp_path):
    original = pdb(tmp_path / "target.pdb")
    target = {**target_identity(original, "A"), "file": "target.pdb"}
    generated = _generated(tmp_path / "gen.cif", rotate=True, perturb=0.6)
    from trex.methods.contracts import complex_identity
    identity = complex_identity(generated, target["sequence"])
    metrics = native.frame_on_target(generated, original, target, identity, tmp_path / "framed.cif")
    assert 0.0 < metrics["target_backbone_ca_rmsd_angstrom"] < 0.6
    assert 0.3 < metrics["target_backbone_ca_max_displacement_angstrom"] <= 0.6 + 1e-6
    import numpy as np
    before, after = read_protein(generated), read_protein(tmp_path / "framed.cif")
    xb = np.array([a.coord for a in before.get_atoms()])
    xa = np.array([a.coord for a in after.get_atoms()])
    # Rigid: all pairwise distances unchanged (no atom replaced or moved relative to another).
    db = np.linalg.norm(xb[:, None] - xb[None], axis=-1)
    da = np.linalg.norm(xa[:, None] - xa[None], axis=-1)
    assert np.abs(db - da).max() < 1e-2
    # In the input frame: unperturbed target CAs land on the input target CAs.
    ref = read_protein(original)
    assert np.linalg.norm(after["A"][25]["CA"].coord - ref["A"][25]["CA"].coord) < 0.3


def test_fixture_pipeline_publishes_and_rejects_per_design(tmp_path, no_convert, monkeypatch):
    task = launch(tmp_path, count=4)
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)

    def run(argv, **kwargs):
        assert "PYTHONPATH" not in kwargs["env"]
        _sample(tmp_path, 0)
        _sample(tmp_path, 1, rotate=True)
        _sample(tmp_path, 2, binder="L" * 30)  # below the requested 50-120
        return type("Done", (), {"returncode": 0})()
    monkeypatch.setattr(native.subprocess, "run", run)
    native.run(tmp_path, task)
    markers = sorted(p.name for p in tmp_path.glob("completed_*.json"))
    assert markers == ["completed_0000.json", "completed_0001.json"]
    marker = json.loads((tmp_path / "completed_0001.json").read_text())
    assert marker["binder_sequence"] == "L" * 60
    assert set(marker["metrics"]) == {"rfd4_proteina_target_backbone_ca_rmsd_angstrom",
                                      "rfd4_proteina_target_backbone_ca_max_displacement_angstrom",
                                      "rfd4_proteina_target_interface_sidechain_rmsd_angstrom"}
    report = json.loads((tmp_path / marker["assessment"]).read_text())
    assert report["sequence_source"] == "rfd4_proteina_codesign"
    assert report["downstream_assessments_pending"] == ["canonical_AF2"]
    assert report["hotspot_atoms"]["rule"] == "exposed_sidechain"
    assert report["native_seed"] == 7 and report["native_binder_chain"] == "B"
    rejected = {r["index"]: r["reason"] for r in json.loads((tmp_path / "rejected_outputs.json").read_text())}
    assert set(rejected) == {2, 3} and "outside [50, 120]" in rejected[2] and rejected[3] == "no generated structure"
    terminal = json.loads((tmp_path / "native_terminal.json").read_text())
    assert terminal["returncode"] == 0


def test_unparsable_design_is_rejected_and_later_designs_still_publish(tmp_path, no_convert, monkeypatch):
    from Bio.PDB.PDBExceptions import PDBConstructionException
    task = launch(tmp_path, count=3)
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)
    real = native.complex_identity

    def identity(path, sequence):
        if Path(path).name == "binder_1_generated.cif":
            raise PDBConstructionException("malformed upstream CIF")
        return real(path, sequence)

    def run(argv, **kwargs):
        for index in range(3):
            _sample(tmp_path, index)
        return type("Done", (), {"returncode": 0})()
    monkeypatch.setattr(native, "complex_identity", identity)
    monkeypatch.setattr(native.subprocess, "run", run)
    native.run(tmp_path, task)
    assert sorted(p.name for p in tmp_path.glob("completed_*.json")) == ["completed_0000.json",
                                                                        "completed_0002.json"]
    rejected = json.loads((tmp_path / "rejected_outputs.json").read_text())
    assert rejected == [{"index": 1, "reason": "PDBConstructionException: malformed upstream CIF"}]


def test_framed_file_has_finite_b_factors(tmp_path):
    """Upstream leaves designed atoms' B-factors undefined; the framed file writes 0.0 instead."""
    import math
    from Bio.PDB.mmcifio import MMCIFIO
    from trex.methods.contracts import complex_identity
    original = pdb(tmp_path / "target.pdb")
    target = {**target_identity(original, "A"), "file": "target.pdb"}
    generated = _generated(tmp_path / "gen.cif")
    model = read_protein(generated)
    binder = complex_identity(generated, target["sequence"])["binder_chain"]
    for atom in model[binder].get_atoms():
        atom.set_bfactor(float("nan"))
    io = MMCIFIO()
    io.set_structure(model)
    io.save(str(generated))
    assert any(math.isnan(a.get_bfactor()) for a in read_protein(generated).get_atoms())
    identity = complex_identity(generated, target["sequence"])
    native.frame_on_target(generated, original, target, identity, tmp_path / "framed.cif")
    framed = read_protein(tmp_path / "framed.cif")
    assert all(math.isfinite(a.get_bfactor()) for a in framed.get_atoms())
    assert {a.get_bfactor() for a in framed[binder].get_atoms()} == {0.0}


def test_collect_waits_for_the_process_to_exit(tmp_path, no_convert):
    task = launch(tmp_path, count=1)
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)
    _sample(tmp_path, 0)
    native.collect(tmp_path, task)
    assert not list(tmp_path.glob("completed_*.json"))
    write_json(tmp_path / "native_terminal.json", {"returncode": 0, "log_sha256": "0" * 64})
    native.collect(tmp_path, task)
    assert [p.name for p in tmp_path.glob("completed_*.json")] == ["completed_0000.json"]


def test_incremental_poll_does_not_recollect_while_worker_publishes(tmp_path, no_convert, monkeypatch):
    task = launch(tmp_path, count=1)
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)
    def finish_generation(*args, **kwargs):
        _sample(tmp_path, 0)
        return native.subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(native.subprocess, "run", finish_generation)
    collect = native._collect
    collectors = []

    def poll_before_worker_publishes(root, frozen):
        collectors.append(root)
        if len(collectors) == 1:
            native.collect(root, frozen)
        collect(root, frozen)

    monkeypatch.setattr(native, "_collect", poll_before_worker_publishes)
    native.run(tmp_path, task)
    assert collectors == [tmp_path]
    assert (tmp_path / "completed_0000.json").is_file()


def test_run_fails_when_no_design_is_valid(tmp_path, no_convert, monkeypatch):
    task = launch(tmp_path, count=2)
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)
    monkeypatch.setattr(native.subprocess, "run", lambda argv, **kw: type("Done", (), {"returncode": 0})())
    with pytest.raises(RuntimeError, match="no valid binder"):
        native.run(tmp_path, task)


def test_parse_output_accepts_published_designs(tmp_path, no_convert, monkeypatch):
    task = launch(tmp_path, count=1)
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)
    monkeypatch.setattr(native.subprocess, "run",
                        lambda argv, **kw: (_sample(tmp_path, 0), type("Done", (), {"returncode": 0})())[1])
    native.run(tmp_path, task)
    from types import SimpleNamespace
    from trex.methods.adapters import parse_output
    from trex.output_parsers import ParserContext
    from trex.execution.score_conversion_scheduling import result_requires_score_conversion
    context = ParserContext("toy", "rb_rfd4_proteina_v1", "fixture", ["fixture"], "rfd4_proteina")
    record, = parse_output(tmp_path, context)
    assert record.bins["output_chain_identity"] == "verified"
    assert record.bins["binder_sequence"] == "L" * 60
    assert not {"sequence", "seq", "binder_sequence"} & record.artifacts.keys()
    lookup = SimpleNamespace(get=lambda family: create_adapter().capability)
    assert result_requires_score_conversion("rfd4_proteina", record, capability_registry=lookup)


def test_failed_or_killed_run_publishes_nothing(tmp_path, no_convert, monkeypatch):
    task = launch(tmp_path, count=2)
    native.prepare(tmp_path, task)
    write_json(tmp_path / "launch.json", task)

    def run(argv, **kwargs):
        _sample(tmp_path, 0)  # a complete-looking file left by a run that then failed
        return type("Done", (), {"returncode": 1})()
    monkeypatch.setattr(native.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="nothing published"):
        native.run(tmp_path, task)
    native.collect(tmp_path, task)  # the controller's incremental parse after the failure
    assert not list(tmp_path.glob("completed_*.json"))


def test_homo_oligomer_chains_are_paired_by_id_and_written_in_input_order(tmp_path):
    original = pdb(tmp_path / "target.pdb", chains=(("A", "AGSY", 1), ("B", "AGSY", 1)))
    target = {**target_identity(original, "A,B"), "file": "target.pdb"}
    # Generated file lists the binder first and chain B before chain A; B is displaced by 0.8 A in x.
    from Bio.PDB import Model, Structure
    from Bio.PDB.mmcifio import MMCIFIO
    source = read_protein(pdb(tmp_path / "gen_src.pdb", chains=(("A", "AGSY", 1), ("B", "AGSY", 1)),
                              binder="L" * 60, binder_chain="C"))
    for atom in source["B"].get_atoms():
        atom.set_coord(atom.coord + [0.8, 0.0, 0.0])
    structure = Structure.Structure("g")
    model = Model.Model(0)
    structure.add(model)
    for name in ("C", "B", "A"):
        chain = source[name]
        source.detach_child(name)
        model.add(chain)
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(tmp_path / "gen.cif"))
    from trex.methods.contracts import complex_identity
    identity = complex_identity(tmp_path / "gen.cif", target["sequence"])
    metrics = native.frame_on_target(tmp_path / "gen.cif", original, target, identity, tmp_path / "framed.cif")
    framed = read_protein(tmp_path / "framed.cif")
    assert [c.id for c in framed] == ["A", "B", "C"]
    assert metrics["target_backbone_ca_max_displacement_angstrom"] < 0.5  # by ID: rigid offset only on B
    assert not list(tmp_path.glob("framed.cif.*.tmp"))


@pytest.mark.skipif(not os.environ.get("TREX_RFD4_PYTHON"), reason="needs the RFD4-Proteina runtime python")
def test_write_target_cif_preserves_every_source_atom(tmp_path):
    import subprocess
    source = pdb(tmp_path / "target.pdb", chains=(("A", "AGSYLMKP", 370), ("B", "GSY", 5)))
    out = tmp_path / "out.cif"
    helper = Path(native.__file__).with_name("write_target_cif.py")
    result = subprocess.run([os.environ["TREX_RFD4_PYTHON"], "-I", str(helper), str(source), str(out), "A,B"],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout.strip().splitlines()[-1])["residues"] == {"A": 8, "B": 3}
    before, after = read_protein(source), read_protein(out)
    assert [c.id for c in after] == ["A", "B"]
    for chain in ("A", "B"):
        old_rows, new_rows = list(before[chain]), list(after[chain])
        assert [r.id[1] for r in new_rows] == list(range(1, len(old_rows) + 1))
        for old, new in zip(old_rows, new_rows):
            assert old.get_resname() == new.get_resname()
            assert {a.get_id() for a in old} == {a.get_id() for a in new}
            for atom in old:
                assert abs(atom.coord - new[atom.get_id()].coord).max() < 1e-3
    # RFD4 resolves contig and selections against label_seq_id (Biopython above reads auth_seq_id).
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    table = MMCIF2Dict(str(out))
    pairs = list(zip(table["_atom_site.label_asym_id"], table["_atom_site.label_seq_id"],
                     table["_atom_site.auth_seq_id"]))
    assert all(label == auth for _, label, auth in pairs)
    assert sorted({(c, int(n)) for c, n, _ in pairs}) == [(c, n) for c, k in (("A", 8), ("B", 3))
                                                          for n in range(1, k + 1)]


@pytest.mark.parametrize("nsteps", [40,60,80])
@pytest.mark.parametrize("preset,mean", [("low",2),("medium",3),("high",5)])
@pytest.mark.parametrize("shape", ["front_loaded","flat"])
def test_sampling_schedule_preserves_step_and_pass_totals(tmp_path,nsteps,preset,mean,shape):
    task = launch(tmp_path)
    task["search_parameters"] = {"nsteps": nsteps, "recycle_preset": preset,
                                "recycle_shape": shape, "backbone_tsr_k": 1.0, "latent_tsr_k": 1}
    settings = native.sampling_settings(task)
    bands = settings["n_recycle_schedule"]
    expanded = [depth for width, depth in bands for _ in range(width)]
    assert len(expanded) == nsteps
    assert sum(expanded) == nsteps*mean == settings["trunk_passes_per_design"]
    assert expanded == sorted(expanded,reverse=True)
    assert all(type(n) is int for band in bands for n in band)
    assert settings["backbone_tsr_k"] == 1 and type(settings["backbone_tsr_k"]) is int
    if shape == "flat":
        assert expanded == [mean]*nsteps
    if nsteps == 60:
        import yaml
        assert bands == yaml.safe_load((tmp_path/"configs/recycle_strategy"/preset/(shape+".yaml")).read_text())["n_recycle_schedule"]
    command = native.rfd4_argv(tmp_path, task)
    assert f"generation.args.nsteps={nsteps}" in command
    assert "generation.model.bb_ca.simulation_step_params.tsr_k=1" in command


@pytest.mark.parametrize("name,value", [("nsteps",True),("nsteps",40.5),
    ("backbone_tsr_k",0),("latent_tsr_k",True),("recycle_shape","midpeak")])
def test_sampling_rejects_undeclared_choices(tmp_path,name,value):
    task = launch(tmp_path)
    task["search_parameters"] = {name: value}
    with pytest.raises(ValueError,match=name):
        native.sampling_settings(task)
