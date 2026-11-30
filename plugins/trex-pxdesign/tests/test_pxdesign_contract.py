"""Scientific regressions for author-numbered targets and native output recovery."""
from __future__ import annotations

import csv
import hashlib
import json

import pytest

from trex.methods.catalog import import_plugin
from trex.methods.contracts import complex_identity, digest, target_identity

native = import_plugin("trex_pxdesign.native")
adapter = import_plugin("trex_pxdesign.adapter")

#: Synthetic full-length target: author numbering starts at 25 (a mature-chain offset), so
#: author residue N is sequence position N - 24. 621 residues, histidines at author 370 and 433.
FIRST_AUTHOR_NUMBER = 25
TARGET_LENGTH = 621
HISTIDINE_AUTHOR_NUMBERS = (370, 433)
_RESIDUES = ("GLY", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "ALA", "ILE", "LEU",
             "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")


def _write_target(path):
    """CA-only single-chain target with an author-number offset (no real coordinates)."""
    lines = []
    for index in range(TARGET_LENGTH):
        number = FIRST_AUTHOR_NUMBER + index
        name = "HIS" if number in HISTIDINE_AUTHOR_NUMBERS else _RESIDUES[index % len(_RESIDUES)]
        lines.append(f"ATOM  {index + 1:5d}  CA  {name} A{number:4d}    "
                     f"{3.8 * index:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{80.:6.2f}           C")
    path.write_text("\n".join(lines + ["TER", "END"]) + "\n")


@pytest.fixture
def launch(tmp_path):
    target_pdb = tmp_path / "target.pdb"
    _write_target(target_pdb)
    target = target_identity(target_pdb, "A")
    assert len(target["sequence"]) == 621
    assert target["sequence"][345] == "H"
    assert target["sequence"][408] == "H"
    target["file"] = target_pdb.name
    (tmp_path / "msa").mkdir()
    for name in ("pairing.a3m", "non_pairing.a3m"):
        (tmp_path / "msa" / name).write_text(">query\n" + target["sequence"] + "\n")
    record = {"family": "pxdesign", "target_id": "synthetic_target", "target": target,
              "runtime": {"target_msas": {hashlib.sha256(target["sequence"].encode()).hexdigest(): {
                              "sequence": target["sequence"], "msa_dir": str(tmp_path / "msa"),
                              "msa_mode": "query_only_fallback"}},
                          "python": "/native/python", "repo": "/native/repo",
                          "checkpoint_dir": "/native/checkpoints",
                          "protenix_checkpoint_dir": "/native/ptx"},
              "length_range": [80, 80], "hotspots_author": ["A370", "A433"],
              "hotspots_sequence": ["H346", "H409"],
              "count": 4, "seed": 12345, "parent": None,
              "protocol": {"native_preset": "extended"}}
    record["protocol_sha256"] = digest(record["protocol"])
    (tmp_path / "launch.json").write_text(json.dumps(record))
    return record


def test_target_and_command_preserve_official_sequence_and_hotspots(tmp_path, launch):
    native.prepare_input(tmp_path, launch)
    yaml = (tmp_path / "pxdesign_input.yaml").read_text()
    assert "crop:" not in yaml
    assert "hotspots: [370, 433]" in yaml
    assert "binder_length: 80" in yaml
    assert "target.pdb" in yaml
    cmd = native.command(tmp_path, launch)
    assert cmd[cmd.index("--N_sample") + 1] == "4"
    assert cmd[cmd.index("--seeds") + 1] == "12345"
    assert cmd[cmd.index("--preset") + 1] == "extended"
    assert cmd[cmd.index("--return_topk") + 1] == "4"  # never more ranked outputs than samples
    launch["count"] = 500  # official extended N_sample; official return_topk 5
    assert native.command(tmp_path, launch)[cmd.index("--return_topk") + 1] == "5"
    assert native.command(tmp_path, launch)[cmd.index("--N_sample") + 1] == "500"
    launch["search_parameters"] = {"return_topk": 8}
    assert native.command(tmp_path, launch)[cmd.index("--return_topk") + 1] == "8"
    metadata = json.loads((tmp_path / "pxdesign_input_metadata.json").read_text())
    assert metadata["msa_provenance"]["target_msas"][hashlib.sha256(launch["target"]["sequence"].encode()).hexdigest()]["msa_mode"] == "query_only_fallback"
    assert "--eval.binder.tools.ptx.load_checkpoint_dir" in cmd


def _native_output(root, launch, *, mutate_target=False, swap_chains=False):
    from Bio.PDB import MMCIFIO, PDBParser
    target_lines = [line for line in (root / "target.pdb").read_text().splitlines()
                    if line.startswith("ATOM")]
    binder = "A" * 80
    binder_lines = [f"ATOM  {8000 + i:5d}  CA  ALA B{i:4d}    "
                    f"{float(i):8.3f}{50.:8.3f}{50.:8.3f}{1.:6.2f}{80.:6.2f}           C"
                    for i in range(1, 81)]
    temporary = root / "native_complex.pdb"
    temporary.write_text("\n".join(target_lines + ["TER"] + binder_lines + ["END"]) + "\n")
    structure = PDBParser(QUIET=True).get_structure("px", str(temporary))
    chains = list(structure[0])
    assert len(chains) == 2
    chains[0].id = "B0" if swap_chains else "A0"
    chains[1].id = "A0" if swap_chains else "B0"
    if mutate_target:
        next(iter(chains[0])).resname = "ALA"
    output = root / "native" / "design_outputs" / native.TASK / "orig_designed"
    output.mkdir(parents=True)
    cif = output / "rank_1.cif"
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(cif))
    summary = output.parent / "summary.csv"
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "rank", "task_name", "sequence", "chosen_struct_type",
            "chosen_struct_path", "af2_iptm", "af2_ipAE", "ptx_iptm", "ptx_iptm_binder"])
        writer.writeheader()
        writer.writerow({"rank": 1, "task_name": native.TASK, "sequence": binder,
                         "chosen_struct_type": "orig",
                         "chosen_struct_path": "orig_designed/rank_1.cif",
                         "af2_iptm": "0.56", "af2_ipAE": "8.4",
                         "ptx_iptm": "0.61", "ptx_iptm_binder": "0.0737"})
    return binder


def test_full_target_cif_result_is_canonicalized_and_idempotent(tmp_path, launch):
    native.prepare_input(tmp_path, launch)
    binder = _native_output(tmp_path, launch)
    native.collect_pxdesign(tmp_path, launch)
    completed = tmp_path / "completed_0000.json"
    row = json.loads(completed.read_text())
    assert row["metrics"]["pxdesign_ptx_iptm"] == 0.61
    assert row["metrics"]["pxdesign_ptx_iptm_binder"] == 0.0737
    assert row["metrics"]["pxdesign_af2_ipAE"] == 8.4
    assert complex_identity(tmp_path / row["pdb"], launch["target"]["sequence"], binder)
    original = completed.read_bytes()
    native.collect_pxdesign(tmp_path, launch)
    assert completed.read_bytes() == original


def _ranked_table(root, launch, n):
    """Rewrite the upstream ranked summary with ``n`` ranked rows (copies of rank 1)."""
    from shutil import copyfile
    summary = root / "native/design_outputs/trex_design/summary.csv"
    with summary.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        first = next(iter(reader))
    source = summary.parent / "orig_designed/rank_1.cif"
    rows = []
    for rank in range(1, n + 1):
        row = dict(first, rank=str(rank), chosen_struct_path=f"orig_designed/rank_{rank}.cif")
        if rank > 1:
            copyfile(source, summary.parent / row["chosen_struct_path"])
        rows.append(row)
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("count,topk,table,expected", [
    (6, None, 5, 5),     # the official extended return_topk 5 of 6 raw samples
    (500, None, 5, 5),   # the official N_sample 500 still returns the top 5
    (6, 8, 6, 6),        # an explicit larger top-k never exceeds the raw samples drawn
    (6, None, 6, 5),     # upstream lists every sample ranked: ranks 1..5 go to L (an official
                         # N_sample 500 launch writes a 500-row summary.csv)
    (12, None, 12, 5),   # a full upstream table (all samples ranked) -> top 5, never more
    (2, None, 3, None),  # more ranked rows than raw samples: fail closed
])
def test_full_upstream_ranked_table_is_truncated_to_reviewed_top_five(tmp_path, launch, count, topk, table,
                                                                      expected):
    launch["count"] = count
    if topk is not None:
        launch["search_parameters"] = {"return_topk": topk}
    native.prepare_input(tmp_path, launch)
    _native_output(tmp_path, launch)
    _ranked_table(tmp_path, launch, table)
    if expected is None:
        with pytest.raises(ValueError, match="exceeds the requested sample count"):
            native.collect_pxdesign(tmp_path, launch)
        assert not list(tmp_path.glob("completed_*.json"))
        return
    native.collect_pxdesign(tmp_path, launch)
    # Every ranked output inside the bound goes to canonical AF2.
    assert len(list(tmp_path.glob("completed_*.json"))) == expected
    assert (tmp_path / f"completed_{expected - 1:04d}.json").exists()
    assessment = json.loads((tmp_path / "assessment_0.json").read_text())
    assert assessment["ranked_outputs"] == expected
    assert assessment["upstream_ranked_outputs"] == table
    assert assessment["requested_samples"] == count
    assert not (tmp_path / f"completed_{expected:04d}.json").exists()  # rank > return_topk never published


@pytest.mark.parametrize("with_flags", [True, False])
def test_upstream_ranked_and_pass_counts_are_published_as_prefixed_native_metrics(tmp_path, launch, with_flags):
    """The full upstream table's ranked/pass counts reach the Planner as pxdesign_-prefixed
    native metrics on every ranked output (never strict/SU). A real PX-500 table, for example:
    500 ranked, 12 AF2-IG-easy passes, top 5 evaluated -> 7 passes beyond return_topk."""
    launch["count"] = 20
    native.prepare_input(tmp_path, launch)
    _native_output(tmp_path, launch)
    _ranked_table(tmp_path, launch, 20)
    summary = tmp_path / "native/design_outputs/trex_design/summary.csv"
    with summary.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if with_flags:
        for row in rows:  # ranks 1..12 pass AF2-IG-easy, 1..3 also AF2-IG; Protenix never
            rank = int(row["rank"])
            row.update({"AF2-IG-easy-success": str(rank <= 12), "AF2-IG-success": str(rank <= 3),
                        "Protenix-success": "False", "Protenix-basic-success": "False"})
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    native.collect_pxdesign(tmp_path, launch)
    completed = sorted(tmp_path.glob("completed_*.json"))
    assert len(completed) == 5
    for path in completed:
        metrics = json.loads(path.read_text())["metrics"]
        assert all(key.startswith("pxdesign_") for key in metrics)
        assert metrics["pxdesign_upstream_ranked_count"] == 20 and metrics["pxdesign_return_topk"] == 5
        if with_flags:
            assert metrics["pxdesign_upstream_pass_count"] == 12
            assert metrics["pxdesign_upstream_pass_count_beyond_topk"] == 7
        else:  # no success column: unknown, never zero
            assert "pxdesign_upstream_pass_count" not in metrics
    assessment = json.loads((tmp_path / "assessment_0.json").read_text())
    assert assessment["upstream_pass_definition"]["any_true_of"] == (
        list(native.UPSTREAM_PASS_COLUMNS) if with_flags else [])


def test_af2_selected_output_without_b_factor_is_published(tmp_path, launch):
    """An AF2-selected rank (chosen_struct_type=af2 in passing-AF2-IG-easy/) is published like any
    other ranked output, although upstream writes that mmCIF without _atom_site.B_iso_or_equiv."""
    from Bio.PDB import MMCIFIO
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    native.prepare_input(tmp_path, launch)
    binder = _native_output(tmp_path, launch)
    outputs = tmp_path / "native" / "design_outputs" / native.TASK
    mmcif = MMCIF2Dict(str(outputs / "orig_designed/rank_1.cif"))
    del mmcif["_atom_site.B_iso_or_equiv"]
    (outputs / "passing-AF2-IG-easy").mkdir()
    io = MMCIFIO()
    io.set_dict(mmcif)
    io.save(str(outputs / "passing-AF2-IG-easy/rank_1.cif"))
    assert "B_iso_or_equiv" not in (outputs / "passing-AF2-IG-easy/rank_1.cif").read_text()
    summary = outputs / "summary.csv"
    with summary.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(chosen_struct_type="af2", chosen_struct_path="passing-AF2-IG-easy/rank_1.cif")
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    native.collect_pxdesign(tmp_path, launch)
    assert not (tmp_path / "rejected_outputs.json").exists()
    row = json.loads((tmp_path / "completed_0000.json").read_text())
    assessment = json.loads((tmp_path / row["assessment"]).read_text())
    assert assessment["native_selection"]["chosen_struct_type"] == "af2"
    assert assessment["native_selection"]["chosen_struct_path"].endswith("passing-AF2-IG-easy/rank_1.cif")
    assert complex_identity(tmp_path / row["pdb"], launch["target"]["sequence"], binder)


def test_mutated_target_is_rejected_with_explicit_reason(tmp_path, launch):
    native.prepare_input(tmp_path, launch)
    _native_output(tmp_path, launch, mutate_target=True)
    native.collect_pxdesign(tmp_path, launch)
    assert not (tmp_path / "completed_0000.json").exists()
    rejected = json.loads((tmp_path / "rejected_outputs.json").read_text())
    assert "full target" in rejected[0]["reason"]


def test_plugin_registers_without_native_import_and_preflight_fails_closed(monkeypatch):
    # Missing-runtime behavior must not depend on the caller's real GPU setup.
    monkeypatch.delenv("TREX_METHODS_RUNTIME", raising=False)
    method = adapter.create_adapter()
    assert method.capability.family == "pxdesign"
    ok, message = method.capability.preflight()
    assert not ok
    assert "TREX_METHODS_RUNTIME" in message or "pxdesign" in message.lower()


def test_parsed_target_uses_official_sequence_after_upstream_relabel(tmp_path, launch):
    from Bio.PDB import MMCIFIO, PDBParser
    structure = PDBParser(QUIET=True).get_structure("target", str(tmp_path / "target.pdb"))
    chain = next(iter(structure[0]))
    chain.id = "A0"
    parsed_dir = tmp_path / "parsed_target"
    parsed_dir.mkdir()
    parsed = parsed_dir / "pxdesign_input_parsed_target.cif"
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(parsed))
    assert native._parsed_target_identity(tmp_path, launch) == parsed
    next(iter(chain)).resname = "ALA"
    io.save(str(parsed))
    with pytest.raises(ValueError, match="differs from the full official sequence"):
        native._parsed_target_identity(tmp_path, launch)


def test_asset_preflight_requires_exact_msa_queries_and_extended_weights(tmp_path, launch, monkeypatch):
    from trex.methods.contracts import sha256
    weights = tmp_path / "tool_weights"
    cutlass = tmp_path / "cutlass"
    jax_cudnn = tmp_path / "jax_cudnn"
    jax_cudnn.mkdir()
    (jax_cudnn / "libcudnn.so.9").write_bytes(b"test fixture")
    (cutlass / "include/cutlass").mkdir(parents=True)
    (cutlass / "include/cutlass/cutlass.h").write_text("test fixture")
    monkeypatch.setattr(adapter.subprocess, "check_output", lambda *a, **k: "f7b19de32c5d1f3cedfc735c2849f12b537522ee\n")
    directories = {
        "checkpoint_dir": tmp_path / "checkpoint",
        "af2_params_dir": weights / "af2",
        "mpnn_weights_dir": weights / "mpnn",
        "protenix_checkpoint_dir": tmp_path / "ptx",
        "ccd_dir": tmp_path / "ccd",
        "msa_dir": tmp_path / "msa",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)  # msa_dir is the launch fixture's MSA directory
    files = [
        directories["checkpoint_dir"] / "pxdesign_v0.1.0.pt",
        directories["af2_params_dir"] / "params_model_1.npz",
        *(directories["af2_params_dir"] / f"params_model_{index}_ptm.npz"
          for index in range(1, 6)),
        directories["mpnn_weights_dir"] / "vanilla_model_weights" / "v_48_020.pt",
        directories["protenix_checkpoint_dir"] / "protenix_base_default_v0.5.0.pt",
        directories["protenix_checkpoint_dir"] / "protenix_mini_default_v0.5.0.pt",
        directories["protenix_checkpoint_dir"] / "protenix_mini_tmpl_v0.5.0.pt",
        directories["ccd_dir"] / "components.cif",
    ]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture")
    for name in ("pairing.a3m", "non_pairing.a3m"):
        path = directories["msa_dir"] / name
        path.write_text(">target\n" + launch["target"]["sequence"] + "\n")
        files.append(path)
    runtime = {key: str(value) for key, value in directories.items() if key != "msa_dir"}
    files.append(jax_cudnn / "libcudnn.so.9")
    runtime.update(tool_weights_root=str(weights), cutlass_path=str(cutlass),
                   jax_cudnn_dir=str(jax_cudnn), cuda_home=str(tmp_path / "cuda"),
                   target_msas={hashlib.sha256(launch["target"]["sequence"].encode()).hexdigest(): {
                       "sequence": launch["target"]["sequence"], "msa_dir": str(directories["msa_dir"])}},
                   assets={str(path): sha256(path) for path in files})
    with pytest.raises(ValueError, match="must declare msa_mode"):
        adapter.validate_assets(runtime)  # a query-only MSA is never an implicit default
    msa_record = next(iter(runtime["target_msas"].values()))
    msa_record["msa_mode"] = "searched"
    with pytest.raises(ValueError, match="holds only the query"):
        adapter.validate_assets(runtime)
    msa_record["msa_mode"] = "query_only_fallback"
    adapter.validate_assets(runtime)
    (directories["msa_dir"] / "pairing.a3m").write_text(">target\nWRONG\n")
    with pytest.raises(ValueError, match="query does not match"):
        adapter.validate_assets(runtime)


def test_native_target_chain_can_be_relabelled_to_second_chain(tmp_path, launch):
    native.prepare_input(tmp_path, launch)
    binder = _native_output(tmp_path, launch, swap_chains=True)
    native.collect_pxdesign(tmp_path, launch)
    report = json.loads((tmp_path / "assessment_0.json").read_text())
    assert report["native_selection"]["target_chain"] == "B0"
    assert report["native_selection"]["binder_chain"] == "A0"
    assert complex_identity(tmp_path / "complex_0.pdb", launch["target"]["sequence"], binder)


def test_range_is_rejected_not_collapsed_to_a_hidden_midpoint(tmp_path, launch):
    # The controller records an explicit exact request; a range never
    # silently becomes (lo+hi)//2 inside the adapter.
    launch["length_range"] = [60, 120]
    with pytest.raises(ValueError, match="exact binder length"):
        native.prepare_input(tmp_path, launch)
    launch["length_range"] = [80, 80]
    native.prepare_input(tmp_path, launch)
    metadata = json.loads((tmp_path / "pxdesign_input_metadata.json").read_text())
    assert metadata["binder_length"] == 80 and metadata["binder_length_choice"] == "exact_request"
