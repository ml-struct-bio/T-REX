"""ZIP and Drive transport regressions, using only synthetic file bytes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import stat
import sys
import types
import zipfile

import pytest

spec = importlib.util.spec_from_file_location(
    "asset_zip_tool", Path(__file__).resolve().parents[2] / "scripts/manage_assets.py"
)
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)
DATA = b"synthetic weights"
ENTRY = {
    "path": "checkpoints/toy",
    "size": len(DATA),
    "sha256": hashlib.sha256(DATA).hexdigest(),
}
COMPONENTS = {"toy": {"files": [ENTRY]}}


def make_zip(tmp_path, name="T-REX-assets/checkpoints/toy", data=DATA):
    path = tmp_path / "release.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, data)
    return path


def test_zip_round_trip_and_idempotence(tmp_path):
    path = make_zip(tmp_path)
    root = tmp_path / "out"
    assets.import_zip(root, path, COMPONENTS)
    output = root / ENTRY["path"]
    inode = output.stat().st_ino
    assets.import_zip(root, path, COMPONENTS)
    assert output.read_bytes() == DATA
    assert output.stat().st_ino == inode


@pytest.mark.parametrize(
    "name",
    [
        "../outside",
        "/absolute",
        "T-REX-assets/../../outside",
        "other/checkpoints/toy",
        "T-REX-assets/a\\b",
    ],
)
def test_zip_paths_rejected_before_writing(tmp_path, name):
    path = make_zip(tmp_path, name)
    root = tmp_path / "out"
    with pytest.raises(ValueError):
        assets.import_zip(root, path, COMPONENTS)
    assert not root.exists()


def test_zip_symlink_rejected(tmp_path):
    path = tmp_path / "release.zip"
    with zipfile.ZipFile(path, "w") as z:
        info = zipfile.ZipInfo("T-REX-assets/checkpoints/toy")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, "../../outside")
    with pytest.raises(ValueError, match="symlink"):
        assets.import_zip(tmp_path / "out", path, COMPONENTS)


def test_zip_duplicate_member_rejected(tmp_path):
    path = make_zip(tmp_path)
    with zipfile.ZipFile(path, "a") as z, pytest.warns(UserWarning):
        z.writestr("T-REX-assets/checkpoints/toy", DATA)
    with pytest.raises(ValueError, match="Duplicate"):
        assets.import_zip(tmp_path / "out", path, COMPONENTS)


def test_zip_wrong_bytes_not_committed(tmp_path):
    path = make_zip(tmp_path, data=b"synthetic invalid")
    with pytest.raises(ValueError, match="match manifest"):
        assets.import_zip(tmp_path / "out", path, COMPONENTS)
    assert not (tmp_path / "out/checkpoints/toy").exists()


def test_zip_keeps_existing_conflicting_file(tmp_path):
    path = make_zip(tmp_path)
    root = tmp_path / "out"
    output = root / ENTRY["path"]
    output.parent.mkdir(parents=True)
    output.write_bytes(b"existing different bytes")
    with pytest.raises(ValueError, match="mismatch"):
        assets.import_zip(root, path, COMPONENTS)
    assert output.read_bytes() == b"existing different bytes"
