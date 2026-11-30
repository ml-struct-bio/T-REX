import json
from pathlib import Path

import pytest
import yaml

from trex import validation
from trex.tests.fixtures.validation import _ONE_RESIDUE_PDB


from trex.tests.fixtures.native_target_preflight import native_fixture  # noqa: F401


@pytest.mark.parametrize("fault", ["missing", "hotspots", "pdb", "selection", "length", "source", "target_filename", "pdb_id"])
@pytest.mark.parametrize("profile", [{"TREX_CAMPAIGN_GOAL_PROFILE": "target_frame_campaign"},
                                     {"TREX_CAMPAIGN_GOAL_PROFILE": "structural_campaign"},
                                     {"TREX_AF2_PROTOCOL": "af2_refold"}])
def test_native_target_mismatch_is_rejected_before_dispatch(tmp_path, monkeypatch, fault, profile):
    for name, value in profile.items():
        monkeypatch.setenv(name, value)
    config, pdb, table, entry = native_fixture(tmp_path)
    if fault in {"source", "target_filename", "pdb_id"}:
        entry.pop(fault)
    elif fault == "hotspots":
        entry["hotspot_residues"] = []
    elif fault == "pdb":
        other = tmp_path / "different.pdb"
        other.write_text(_ONE_RESIDUE_PDB.replace("11.104", "11.204"))
        entry["target_path"] = str(other)
    elif fault == "selection":
        entry["target_input"] = "B"
    elif fault == "length":
        entry.pop("binder_length")
    table.write_text(yaml.safe_dump({"target_dict_cfg": {} if fault == "missing" else {"fixture": entry}}))
    monkeypatch.setenv("TREX_COMPLEXA_REPO", str(tmp_path))
    checks = validation.validate_install(target="fixture", enabled_families=["complexa_beam"],
                                         target_config=config, target_pdb=pdb, require_backends=True)
    native = next(c for c in checks if c.name == "Complexa native target")
    assert native.required and native.status == "fail"


def test_native_target_accepts_identical_bytes_at_another_path(tmp_path):
    config, pdb, table, entry = native_fixture(tmp_path)
    copy = tmp_path / "copy.pdb"
    copy.write_bytes(pdb.read_bytes())
    entry["target_path"] = "copy.pdb"
    table.write_text(yaml.safe_dump({"target_dict_cfg": {"fixture": entry}}))
    assert validation._complexa_target_check(tmp_path, config, pdb, "fixture", required=True).passed


def test_native_target_missing_is_optional_without_required_backends(tmp_path):
    config, pdb, _, _ = native_fixture(tmp_path)
    check = validation._complexa_target_check(tmp_path, config, pdb, "fixture", required=False)
    assert check.status == "warn" and not check.required


@pytest.mark.parametrize("source_fails", [False, True])
def test_complexa_launch_exports_plain_environment_assignments(tmp_path, source_fails):
    import os
    import subprocess
    import sys
    from trex.backends.complexa import build_complexa_shell_command

    repo = tmp_path / "repository with spaces"
    for package in ["src/proteinfoundation", "community_models/colabdesign"]:
        directory = repo / package
        directory.mkdir(parents=True)
        (directory / "__init__.py").write_text("")
    (repo / "env.sh").write_text("DATA_PATH='fixture data'\nCKPT_PATH='fixture weights'\n" +
                                  ("return 1\n" if source_fails else ""))
    (repo / "src/proteinfoundation/generate.py").write_text(
        'import os,json; print(json.dumps({k:os.environ[k] for k in ["DATA_PATH","CKPT_PATH"]}))\n')
    env = dict(os.environ)
    env.pop("DATA_PATH", None)
    env.pop("CKPT_PATH", None)
    command = build_complexa_shell_command(repo=repo, python=Path(sys.executable), overrides=[])
    result = subprocess.run(["bash", "-c", command], env=env, capture_output=True, text=True)
    if source_fails:
        assert result.returncode != 0 and not result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {"DATA_PATH": "fixture data", "CKPT_PATH": "fixture weights"}


@pytest.mark.parametrize("contig", ["A", "A1", "A2-1", "A1:1", "A-1-1"])
def test_native_target_rejects_invalid_contig_before_gpu(tmp_path, contig):
    config, pdb, table, entry = native_fixture(tmp_path)
    entry["target_input"] = contig
    table.write_text(yaml.safe_dump({"target_dict_cfg": {"fixture": entry}}))
    check = validation._complexa_target_check(tmp_path, config, pdb, "fixture", required=True)
    assert check.status == "fail"
