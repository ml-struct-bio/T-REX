"""Asset transport tests use synthetic bytes, never model execution."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

import pytest

SPEC = importlib.util.spec_from_file_location(
    "manage_assets", Path(__file__).resolve().parents[2] / "scripts/manage_assets.py"
)
assets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assets)


def entry(path, data=b"synthetic asset", **kwargs):
    return {
        "path": path,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        **kwargs,
    }


def manifest(*entries):
    return {
        "schema_version": "trex.assets.v1",
        "components": {"fixture": {"files": list(entries)}},
    }


@pytest.mark.parametrize(
    "name",
    [
        "../escape",
        "/absolute",
        "a/../../b",
        "a//b",
        "a/./b",
        "a\\b",
        "",
        ".",
        "x\ny",
        "C:/file",
    ],
)
def test_reject_unsafe_manifest_paths(tmp_path, name):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest(entry(name))))
    with pytest.raises(ValueError):
        assets.load_manifest(path)


def test_duplicate_paths_rejected(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest(entry("same"), entry("same"))))
    with pytest.raises(ValueError, match="Duplicate"):
        assets.load_manifest(path)


def test_local_fetch_idempotent_and_hashes_content(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model").write_bytes(b"synthetic asset")
    root = tmp_path / "dest"
    components = manifest(entry("model"))["components"]
    assets.fetch(root, components, base_url=None, source_dir=source)
    original_inode = (root / "model").stat().st_ino
    assets.fetch(root, components, base_url=None, source_dir=source)
    assert (root / "model").stat().st_ino == original_inode
    assert (root / "model").read_bytes() == (source / "model").read_bytes()
    (root / "model").write_bytes(b"synthetic wrong")
    with pytest.raises(ValueError, match="SHA256"):
        assets.fetch(root, components, base_url=None, source_dir=source)
    assert (root / "model").read_bytes() == b"synthetic wrong"


@pytest.mark.parametrize(
    "wrong", [b"short", b"much longer than the expected size", b"synthetic wrong"]
)
def test_bad_download_never_committed(tmp_path, wrong):
    target = tmp_path / "model"
    with pytest.raises(ValueError):
        assets.install_stream(io.BytesIO(wrong), target, entry("model"))
    assert not target.exists()
    assert not list(tmp_path.glob(".trex-asset-*"))


def test_interrupted_transfer_cleans_temporary(tmp_path):
    class Interrupted:
        def read(self, size):
            raise OSError("connection interrupted")

    with pytest.raises(OSError):
        assets.install_stream(Interrupted(), tmp_path / "model", entry("model"))
    assert not list(tmp_path.iterdir())


def test_linked_folder_is_read_but_never_written(tmp_path):
    root, linked = tmp_path / "assets", tmp_path / "model folder"
    root.mkdir(), linked.mkdir()
    (linked / "a").write_bytes(b"synthetic asset")
    (root / "outside").symlink_to(linked, target_is_directory=True)
    m = {"components": {"x": {"files": [entry("outside/a")]}}}
    assets.verify(root, m["components"])  # existing linked file passes SHA256
    m["components"]["x"]["files"].append(entry("outside/b"))
    (tmp_path / "src/outside").mkdir(parents=True)
    (tmp_path / "src/outside/b").write_bytes(b"synthetic asset")
    with pytest.raises(ValueError, match="linked folder"):
        assets.fetch(root, m["components"], base_url=None, source_dir=tmp_path / "src")
    assert sorted(p.name for p in linked.iterdir()) == ["a"]


def test_concurrent_destination_is_preserved(tmp_path):
    dest = tmp_path / "model"
    dest.write_bytes(b"other process")
    with pytest.raises(FileExistsError):
        assets.install_stream(io.BytesIO(b"synthetic asset"), dest, entry("model"))
    assert dest.read_bytes() == b"other process"


def archive_bytes(*members):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as archive:
        for name, data, link in members:
            info = tarfile.TarInfo(name)
            if link:
                info.type = tarfile.SYMTYPE
                info.linkname = "../../outside"
                archive.addfile(info)
            else:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return out.getvalue()


def test_archive_extracts_only_declared_regular_members(tmp_path, monkeypatch):
    content = archive_bytes(
        ("../../outside", b"ignored", False), ("./model", b"synthetic asset", False)
    )
    monkeypatch.setattr(assets, "open_url", lambda _: io.BytesIO(content))
    assets.fetch_archive(
        tmp_path,
        "https://example.test/archive",
        [entry("weights/model", archive_member="model")],
    )
    assert (tmp_path / "weights/model").read_bytes() == b"synthetic asset"
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == [
        "weights",
        "weights/model",
    ]


def test_archive_rejects_declared_symlink(tmp_path, monkeypatch):
    content = archive_bytes(("model", b"", True))
    monkeypatch.setattr(assets, "open_url", lambda _: io.BytesIO(content))
    with pytest.raises(ValueError, match="Invalid archive"):
        assets.fetch_archive(
            tmp_path,
            "https://example.test/archive",
            [entry("model", archive_member="model")],
        )
    assert not (tmp_path / "model").exists()


def test_archive_missing_member_fails(tmp_path, monkeypatch):
    content = archive_bytes(("other", b"ignored", False))
    monkeypatch.setattr(assets, "open_url", lambda _: io.BytesIO(content))
    with pytest.raises(ValueError, match="missing"):
        assets.fetch_archive(
            tmp_path,
            "https://example.test/archive",
            [entry("model", archive_member="model")],
        )


def setup_fixture(tmp_path):
    root = tmp_path / "asset folder"
    paths = {
        "complexa": "checkpoints/complexa/complexa.ckpt",
        "af2": "checkpoints/af2/params_model_1.npz",
        "proteinmpnn": "checkpoints/proteinmpnn/v_48_020.pt",
        "qwen": "checkpoints/Qwen3.6-27B-FP8/fixture",
        "targets": "targets/toy.txt",
    }
    m = {"components": {}}
    for key, path in paths.items():
        f = root / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"synthetic asset")
        m["components"][key] = {"files": [entry(path)]}
    backends = [tmp_path / name for name in ("complexa", "community")]
    for backend in backends:
        backend.mkdir()
    return root, m, backends, tmp_path / "env file.sh"


@pytest.mark.parametrize("shared_checkout", [False, True])
def test_configure_shared_af2_and_quoted_paths_idempotent(tmp_path, shared_checkout):
    root, m, backends, env = setup_fixture(tmp_path)
    if shared_checkout:
        backends[1] = backends[0]
    assets.configure(root, m, *backends, env)
    source = (root / "checkpoints/af2/params_model_1.npz").resolve()
    for backend in backends:
        assert (backend / "community_models/ckpts/AF2/params_model_1.npz").resolve() == source
    assert "export TREX_TARGET_ASSET_ROOT='" in env.read_text()
    original = env.read_bytes()
    assets.configure(root, m, *backends, env)
    assert env.read_bytes() == original


def test_configure_checks_all_conflicts_before_writing(tmp_path):
    root, m, backends, env = setup_fixture(tmp_path)
    collision = backends[1] / "community_models/ckpts/AF2/params_model_1.npz"
    collision.parent.mkdir(parents=True)
    collision.write_bytes(b"old data")
    with pytest.raises(ValueError, match="mismatch"):
        assets.configure(root, m, *backends, env)
    assert not (backends[0] / "ckpts").exists()
    assert not env.exists()
    assert collision.read_bytes() == b"old data"


def test_configure_environment_conflict_preserves_existing(tmp_path):
    root, m, backends, env = setup_fixture(tmp_path)
    env.write_text("existing settings\n")
    with pytest.raises(ValueError, match="overwrite"):
        assets.configure(root, m, *backends, env)
    assert not (backends[0] / "ckpts").exists()
    assert env.read_text() == "existing settings\n"


def test_configure_env_cannot_collide_with_planned_link(tmp_path):
    root, m, backends, _ = setup_fixture(tmp_path)
    with pytest.raises(ValueError, match="conflicts"):
        assets.configure(root, m, *backends, backends[0] / "ckpts/complexa.ckpt")
    assert not (backends[0] / "ckpts").exists()


def test_real_manifest_is_portable_and_has_expected_components():
    m = assets.load_manifest(assets.DEFAULT_MANIFEST)
    assert set(m["components"]) == {
        "complexa",
        "af2",
        "proteinmpnn",
        "qwen",
        "qwen4",
        "targets",
        "documentation",
    }
    text = assets.DEFAULT_MANIFEST.read_text()
    assert "/scratch/" not in text and "/home/" not in text
    target_files = {
        f["target"]: f
        for f in m["components"]["targets"]["files"]
        if f["path"].endswith(".pdb")
    }
    assert set(target_files) == {
        "betv1",
        "cbago",
        "cd45",
        "her2aav",
        "il7ra",
        "pdl1",
        "sc2rbd",
    }
    root = Path(__file__).resolve().parents[2]
    registry = json.loads((root / "config/targets/registry.json").read_text())[
        "targets"
    ]
    hashes = json.loads((root / "config/targets/assets.sha256.json").read_text())[
        "targets"
    ]
    assert set(registry) == set(hashes) == set(target_files) | {"sc2rbd"}
    for name, entry in target_files.items():
        assert entry["path"] == "targets/" + registry[name]["pdb"]
        assert entry["sha256"] == hashes[name]["sha256"]
        assert entry["size"] == hashes[name]["bytes"]
    for prefix in ("config/targets", "trex/data/config/targets"):
        configs = set((root / prefix).glob("*.json"))
        assert {p.name for p in configs} == {
            "registry.json",
            "assets.sha256.json",
            *(entry["config"] for entry in registry.values()),
        }
    for entry in registry.values():
        relative = Path("config/targets") / entry["config"]
        assert (root / relative).read_bytes() == (
            root / "trex/data" / relative
        ).read_bytes()


def test_documentation_fetch_and_import_preserve_notices_and_setup(tmp_path):
    import zipfile

    m = assets.load_manifest(assets.DEFAULT_MANIFEST)
    components = assets.selected_components(m, ["documentation"])
    fetched = tmp_path / "fetched"
    assets.fetch(fetched, components, base_url=None, source_dir=None)
    archive = tmp_path / "docs.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for entry_ in components["documentation"]["files"]:
            z.write(fetched / entry_["path"], "T-REX-assets/" + entry_["path"])
    installed = tmp_path / "installed"
    assets.import_zip(installed, archive, components)
    for name in [
        "README.md",
        "SETUP.md",
        "VERSIONS.json",
        "CITATIONS.md",
        "THIRD_PARTY_NOTICES.md",
    ]:
        assert (installed / name).read_bytes() == (fetched / name).read_bytes()
    versions = json.loads((installed / "VERSIONS.json").read_text())
    lock = installed / versions["default_serving_profile"]["lock"]
    assert (
        hashlib.sha256(lock.read_bytes()).hexdigest()
        == versions["default_serving_profile"]["lock_sha256"]
    )


@pytest.mark.parametrize(
    "bundle_path,source_path",
    [
        ("setup/serving_requirements.lock.txt", "config/trex/serving_requirements.lock.txt"),
        ("setup/complexa_requirements.lock.txt", "config/trex/complexa_requirements.lock.txt"),
        ("setup/complexa-dependencies.patch", "external/patches/complexa-dependencies.patch"),
        ("setup/bindcraft-production.patch", "external/patches/bindcraft-production.patch"),
    ],
)
def test_bundled_installation_inputs_match_checkout(bundle_path, source_path):
    manifest = assets.load_manifest(assets.DEFAULT_MANIFEST)
    entries = {e["path"]: e for e in manifest["components"]["documentation"]["files"]}
    entry = entries[bundle_path]
    content = (assets.REPO / source_path).read_bytes()
    assert entry["text"].encode() == content
    assert entry["size"] == len(content)
    assert entry["sha256"] == hashlib.sha256(content).hexdigest()


def test_bundled_profiles_and_validation_scope_are_current():
    manifest = assets.load_manifest(assets.DEFAULT_MANIFEST)
    docs = {e["path"]: e for e in manifest["components"]["documentation"]["files"]}
    versions = json.loads(docs["VERSIONS.json"]["text"])
    for name in ("serving", "complexa"):
        profile = json.loads(docs[f"setup/{name}_environment.json"]["text"])
        expected = json.loads(
            (assets.REPO / f"config/reproducibility/{name}_environment.json").read_text()
        )
        expected["lock"] = f"setup/{name}_requirements.lock.txt"
        if name == "serving":
            expected["historical_inventory"] = (
                "Study inventory is recorded in the code release; use this profile for installation."
            )
        else:
            expected["dependency_patch"] = "setup/complexa-dependencies.patch"
        assert profile == expected == versions[f"default_{name}_profile"]
        assert profile["lock_sha256"] == docs[profile["lock"]]["sha256"]
    backends = versions["observed_backend_environments"]
    for backend in backends.values():
        assert backend["fresh_install_validated"] is True
        assert backend["dependency_check"] == "passed: zero conflicts"
        assert backend["lock_sha256"] == docs[backend["lock"]]["sha256"]
    # v1.1.0 installs no BindCraft (v1) or BoltzGen environment, and the bundle has no files for them.
    assert set(backends) == {"complexa"}
    assert not set(docs) & {"setup/bindcraft_requirements.lock.txt", "setup/boltzgen_requirements.lock.txt"}
    assert versions["validation_scope"]["immutable_final_release_replay"] is False
    assert "T-REX-publication/scripts" not in docs["SETUP.md"]["text"]
    assert "11 metadata" not in docs["SETUP.md"]["text"]


def test_every_asset_has_a_pinned_download_source():
    """trex setup downloads every component from its upstream source; no file may lack one."""
    manifest = assets.load_manifest(assets.DEFAULT_MANIFEST)
    assert manifest["release"] == "1.1.0"
    for name, component in manifest["components"].items():
        for entry in component["files"]:
            assert entry.get("url") or entry.get("text") is not None or (
                "archive_member" in entry and component.get("archive_url")), (name, entry["path"])
            if entry.get("url"):
                assert entry["url"].startswith("https://"), entry["url"]


def test_configure_connects_qwen_only_when_installed(tmp_path):
    root, m, backends, env = setup_fixture(tmp_path)
    qwen = root / m["components"]["qwen"]["files"][0]["path"]
    second = "checkpoints/Qwen3.6-27B-FP8/second"
    (root / second).write_bytes(b"synthetic asset")
    m["components"]["qwen"]["files"].append(entry(second))
    qwen.unlink()  # interrupted download: one of two files present
    assets.configure(root, m, *backends, env)
    assert "TREX_QWEN_MODEL_PATH" not in env.read_text()
    qwen.write_bytes(b"synthetic asset")
    env.unlink()
    assets.configure(root, m, *backends, env)
    assert "TREX_QWEN_MODEL_PATH" in env.read_text()
    qwen.write_bytes(b"synthetic assex")  # same size, other bytes
    env.unlink()
    with pytest.raises(ValueError, match="SHA256"):
        assets.configure(root, m, *backends, env)
