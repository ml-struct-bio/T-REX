"""Generic heterogeneous target inputs, independent of any campaign target."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from trex.methods.catalog import import_plugin
from trex.methods.contracts import target_identity, translate_hotspots

native = import_plugin("trex_pxdesign.native")
adapter = import_plugin("trex_pxdesign.adapter")


def fixture(root, sequences=("AGC", "KKG", "VV")):
    names = {"A": "ALA", "G": "GLY", "C": "CYS", "K": "LYS", "V": "VAL"}
    rows = []
    records = {}
    for index, seq in enumerate(sequences):
        chain = chr(65 + index)
        for n, aa in enumerate(seq, 1):
            rows.append(f"ATOM  {len(rows)+1:5d}  CA  {names[aa]} {chain}{n:4d}    "
                        f"{n*3.8:8.3f}{index*10.:8.3f}{0.:8.3f}{1.:6.2f}{80.:6.2f}           C")
        key = hashlib.sha256(seq.encode()).hexdigest()
        directory = root / key
        directory.mkdir(exist_ok=True)
        for filename in ("pairing.a3m", "non_pairing.a3m"):
            (directory / filename).write_text(">query\n" + seq + "\n")
        records[key] = {"sequence": seq, "msa_dir": str(directory), "msa_mode": "query_only_fallback"}
    pdb = root / "target.pdb"
    pdb.write_text("\n".join(rows) + "\nEND\n")
    target = target_identity(pdb, [chr(65+i) for i in range(len(sequences))])
    target["file"] = pdb.name
    hotspots = [chr(64+len(sequences))+"2"]
    return {"family":"pxdesign", "target_id":"generic", "target":target,
            "runtime":{"target_msas":records, "python":"/python", "checkpoint_dir":"/model",
                       "protenix_checkpoint_dir":"/ptx"},
            "hotspots_author":hotspots, "hotspots_sequence":translate_hotspots(hotspots,target),
            "length_range":[80,80], "count":1, "seed":7}


@pytest.mark.parametrize("sequences", [("AGC",), ("AGC","AGC"), ("AGC","KKG","VV")])
def test_each_physical_chain_uses_its_matching_msa(tmp_path, sequences):
    launch = fixture(tmp_path, sequences)
    native.prepare_input(tmp_path, launch)
    config = yaml.safe_load((tmp_path/"pxdesign_input.yaml").read_text())
    assert list(config["target"]["chains"]) == [chr(65+i) for i in range(len(sequences))]
    for chain, seq in zip(config["target"]["chains"], sequences):
        path = Path(config["target"]["chains"][chain]["msa"])
        assert (path/"non_pairing.a3m").read_text().splitlines()[1] == seq
    metadata = json.loads((tmp_path/"pxdesign_input_metadata.json").read_text())
    assert len(metadata["target_msas"]) == len(sequences)


def test_swapped_query_and_missing_chain_do_not_reach_native(tmp_path):
    launch = fixture(tmp_path)
    record = next(iter(launch["runtime"]["target_msas"].values()))
    Path(record["msa_dir"],"non_pairing.a3m").write_text(">wrong\nKKK\n")
    with pytest.raises(ValueError, match="query does not match"):
        native.prepare_input(tmp_path, launch)
    assert not (tmp_path/"pxdesign_input.yaml").exists()
    Path(record["msa_dir"],"non_pairing.a3m").write_text(">query\nAGC\n")
    launch["runtime"]["target_msas"].pop(next(iter(launch["runtime"]["target_msas"])))
    with pytest.raises(ValueError, match="MSA.*target"):
        native.prepare_input(tmp_path, launch)


@pytest.mark.parametrize("steps", [200,400,600])
def test_step_choice_reaches_native_command_and_metadata(tmp_path, steps):
    launch=fixture(tmp_path)
    launch["search_parameters"]={"nsteps":steps}
    native.prepare_input(tmp_path,launch)
    cmd=native.command(tmp_path,launch)
    assert cmd[cmd.index("--N_step")+1] == str(steps)
    assert json.loads((tmp_path/"pxdesign_input_metadata.json").read_text())["diffusion_steps"]==steps


def test_equal_numeric_enums_normalize_before_execution():
    from trex.backend_manifest import _validate_settings
    cap=adapter.create_adapter().capability
    normalized, errors=_validate_settings(cap,{"return_topk":5.0})
    assert errors == []
    assert type(normalized["return_topk"]) is int
    assert native.return_topk({"search_parameters":normalized,"count":8})==5

def test_campaign_binding_preserves_explicit_query_only_and_distinct_queries(tmp_path):
    from types import SimpleNamespace as NS
    from trex.campaign.models import TargetInput
    from trex.campaign import target_assets
    launch = fixture(tmp_path)
    records=launch["runtime"]["target_msas"]
    inputs={chr(65+i):{"unpaired":str(Path(r["msa_dir"])/"non_pairing.a3m"),
                      "pxdesign_msa_mode":"query_only_fallback"} for i,r in enumerate(records.values())}
    target=TargetInput("generic",msa=target_assets.parse_msa(inputs,tmp_path))
    defn=NS(campaign=NS(target=target),target_pdb=tmp_path/"target.pdb",
            constraint=NS(chain_ids=["A","B","C"]),methods={"pxdesign":{}},template={"observations":{}})
    original_msa = tmp_path / "old_msa"
    original_msa.mkdir()
    for name in ("pairing.a3m", "non_pairing.a3m"):
        (original_msa / name).write_text(">query\nTTT\n")
    original_record = {"sequence": "TTT", "msa_dir": str(original_msa),
                       "msa_mode": "query_only_fallback"}
    original_runtime = {"target_msas": {hashlib.sha256(b"TTT").hexdigest(): original_record},
        "assets": {str(path): target_assets.file_sha256(path) for path in original_msa.iterdir()}}
    old = tmp_path / "runtime.json"
    old.write_text(json.dumps({"methods": {"pxdesign": original_runtime}}))
    original_bytes = old.read_bytes()
    registry={"methods_runtime":target_assets._ref(old)}
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    bound,files,_=target_assets.bind_registry(defn,registry,alias/"prepared",require_qualification=False)
    runtime=json.loads(Path(bound["methods_runtime"]["path"]).read_text())["methods"]["pxdesign"]
    assert old.read_bytes() == original_bytes
    assert len(runtime["target_msas"])==3
    assert {r["sequence"] for r in runtime["target_msas"].values()}=={"AGC","KKG","VV"}
    assert all(r["msa_mode"]=="query_only_fallback" for r in runtime["target_msas"].values())
    assert all("old_msa" not in name for name in runtime["assets"])
    assert all(str(Path(name).resolve()) == name for name in runtime["assets"])
    assert all(target_assets.file_sha256(Path(name))==sha for name,sha in runtime["assets"].items())
    frozen=json.loads((tmp_path/"prepared/native_inputs/target_msa/binding.json").read_text())
    assert all(row["pxdesign_msa_mode"]=="query_only_fallback" for row in frozen["authored"].values())
    victim=next(iter(runtime["target_msas"].values()))
    Path(victim["msa_dir"],"non_pairing.a3m").write_text(">query\n"+victim["sequence"]+"\n>new\n"+victim["sequence"]+"\n")
    with pytest.raises(ValueError,match="changed"):
        adapter.alignment_provenance(victim,runtime["assets"])


@pytest.mark.parametrize("value", [True, 400.5, float("nan"), float("inf"), "400"])
def test_invalid_steps_are_not_rounded_or_silently_replaced(tmp_path,value):
    launch=fixture(tmp_path)
    launch["search_parameters"]={"nsteps":value}
    with pytest.raises(ValueError):
        native.diffusion_steps(launch)
