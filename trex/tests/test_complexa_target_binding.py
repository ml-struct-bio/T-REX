"""Native target conversion without changing backend code or shared registries."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from trex.backends.complexa_target import CONFIG_ENV, config_directory, prepare_config
from trex.backends.complexa import build_complexa_overrides, build_complexa_shell_command
from trex.campaign_entry import _manifest_files_unchanged, _ref
from trex.length_policy import complexa_registry_domain
from trex.tests.fixtures.native_target_preflight import native_fixture
from trex.validation import _complexa_target_check


def setup(tmp_path, *, registered=False):
    repo = tmp_path / "generator"
    repo.mkdir()
    config, pdb, table, entry = native_fixture(repo)
    table.write_text(yaml.safe_dump({"target_dict_cfg": {"fixture": entry} if registered else {}}))
    (repo / "configs/unchanged.yaml").write_text("samples: 16\n")
    constraint = SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=["A1"])
    args = dict(repo=repo, constraint=constraint, constraint_path=config, pdb=pdb,
                length_request=[80, 150], families=["complexa_beam", "complexa_mcts"])
    return args, table


def test_generated_input_reaches_all_native_consumers(tmp_path, monkeypatch):
    args, table = setup(tmp_path)
    original = table.read_bytes()
    prepared = prepare_config(**args, destination=tmp_path / "run/native")
    monkeypatch.setenv(CONFIG_ENV, str(prepared["directory"]))
    assert config_directory(args["repo"]) == prepared["directory"]
    assert table.read_bytes() == original
    assert _complexa_target_check(args["repo"], args["constraint_path"], args["pdb"],
                                  "fixture", required=True).passed
    domain = complexa_registry_domain(args["repo"], "fixture")
    assert (domain.lo, domain.hi) == (80, 150)
    monkeypatch.setenv("TREX_BINDER_LENGTH_LIMITS", "10,250")
    overrides = build_complexa_overrides(family="complexa_beam", candidate_id="c", config_delta={},
                                         target_id="fixture", run_name="r", repo=args["repo"], campaign_seed=0)
    command = build_complexa_shell_command(repo=args["repo"], python=Path(sys.executable), overrides=overrides)
    assert str(prepared["directory"]) in command and "++generation.task_name=fixture" in command
    assert str(args["repo"] / "src") in command  # Original imports, not a copied implementation.
    assert "++ckpt_path=" + str(args["repo"] / "ckpts") in command
    assert (prepared["directory"] / "unchanged.yaml").read_bytes() == (args["repo"] / "configs/unchanged.yaml").read_bytes()


def test_valid_existing_target_preserves_native_config_bytes(tmp_path):
    args, table = setup(tmp_path, registered=True)
    prepared = prepare_config(**args, destination=tmp_path / "run/native")
    assert (prepared["directory"] / "targets/targets_dict.yaml").read_bytes() == table.read_bytes()
    assert json.loads((prepared["directory"].parent / "binding.json").read_text())["target_entry"] == "preserved"


def test_two_targets_prepare_concurrently_without_shared_writes(tmp_path):
    args, table = setup(tmp_path)
    original = table.read_bytes()
    def one(target):
        config = tmp_path / (target + ".json")
        config.write_text(json.dumps(dict(target_id=target, chain_ids=["A"], hotspots=["A1"])))
        return prepare_config(**{**args, "constraint_path": config,
            "constraint": SimpleNamespace(target_id=target, chain_ids=["A"], hotspots=["A1"])},
            destination=tmp_path / target)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(one, ["targetA", "targetB"]))
    assert table.read_bytes() == original
    for target, result in zip(["targetA", "targetB"], results):
        native = yaml.safe_load((result["directory"] / "targets/targets_dict.yaml").read_text())
        assert set(native["target_dict_cfg"]) == {target}


@pytest.mark.parametrize("fault", ["hotspots", "pdb", "config", "backend"])
def test_mismatch_or_postprepare_drift_is_rejected(tmp_path, monkeypatch, fault):
    args, _ = setup(tmp_path)
    native = prepare_config(**args, destination=tmp_path / "run/native")
    manifest = {"files": {str(p): _ref(p) for p in native["files"]}}
    monkeypatch.setenv(CONFIG_ENV, str(native["directory"]))
    if fault == "backend":
        with pytest.raises(ValueError, match="different generation"):
            config_directory(tmp_path / "other")
    elif fault == "config":
        (native["directory"] / "unchanged.yaml").write_text("samples: 1000\n")
        assert _manifest_files_unchanged(tmp_path, manifest)
    else:
        if fault == "hotspots":
            args["constraint_path"].write_text(json.dumps({"chain_ids": ["A"], "hotspots": []}))
        else:
            changed = tmp_path / "other.pdb"
            changed.write_text(args["pdb"].read_text().replace("11.104", "11.204"))
            args["pdb"] = changed
        assert not _complexa_target_check(args["repo"], args["constraint_path"], args["pdb"],
                                          "fixture", required=True).passed


@pytest.mark.parametrize("lengths", [None, {"complexa_beam": [80, 150], "complexa_mcts": [90, 120]}])
def test_missing_or_incompatible_length_declarations_are_not_invented(tmp_path, lengths):
    args, _ = setup(tmp_path)
    with pytest.raises(ValueError):
        prepare_config(**{**args, "length_request": lengths}, destination=tmp_path / "run/native")


def test_native_shell_uses_derived_target_without_changing_backend(tmp_path, monkeypatch):
    args, _ = setup(tmp_path)
    repo = args["repo"]
    for relative in ["src/proteinfoundation", "community_models/colabdesign"]:
        package = repo / relative
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
    script = repo / "src/proteinfoundation/generate.py"
    script.write_text('import sys,json,yaml,pathlib\n'
        'p=pathlib.Path(sys.argv[sys.argv.index("--config-path")+1])\n'
        'print(json.dumps(yaml.safe_load((p/"targets/targets_dict.yaml").read_text())["target_dict_cfg"]["fixture"]))\n')
    (repo / "env.sh").write_text("true\n")
    before = hashlib.sha256(script.read_bytes()).hexdigest()
    native = prepare_config(**args, destination=tmp_path / "run/native")
    monkeypatch.setenv(CONFIG_ENV, str(native["directory"]))
    command = build_complexa_shell_command(repo=repo, python=Path(sys.executable), overrides=[])
    result = subprocess.run(["bash", "-c", command], env=dict(os.environ), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["hotspot_residues"] == ["A1"]
    assert hashlib.sha256(script.read_bytes()).hexdigest() == before


def test_native_default_without_prepared_binding_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv(CONFIG_ENV, raising=False)
    assert config_directory(tmp_path) == tmp_path / "configs"


@pytest.mark.parametrize("residues", [[(1, " "), (3, " ")], [(1, "A")], [(0, " ")]])
def test_unsupported_numbering_is_not_silently_rewritten(tmp_path, residues):
    args, _ = setup(tmp_path)
    args["pdb"].write_text("".join(
        f"ATOM  {i+1:5d}  CA  ALA A{number:4d}{icode}   {1.:8.3f}{2.:8.3f}{3.:8.3f}  1.00 95.00           C\n"
        for i, (number, icode) in enumerate(residues)) + "END\n")
    with pytest.raises(ValueError, match="contiguous positive residue"):
        prepare_config(**args, destination=tmp_path / "run/native")


def test_external_pdb_mutation_is_rejected_even_at_same_path(tmp_path, monkeypatch):
    args, _ = setup(tmp_path)
    native = prepare_config(**args, destination=tmp_path / "run/native")
    monkeypatch.setenv(CONFIG_ENV, str(native["directory"]))
    args["pdb"].write_text(args["pdb"].read_text().replace("11.104", "11.204"))
    with pytest.raises(ValueError, match="target_pdb changed"):
        config_directory(args["repo"])
