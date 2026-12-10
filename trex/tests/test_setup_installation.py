from __future__ import annotations

from pathlib import Path

import pytest

from trex.setup_installation import (
    MANAGED_HEADER,
    SetupError,
    _assets_complete,
    _complexa_environment,
    _managed_write,
)


def test_assets_complete_checks_every_manifest_file(tmp_path: Path) -> None:
    root = tmp_path / "assets"
    root.mkdir()
    item = root / "checkpoint.bin"
    item.write_bytes(b"1234")
    manifest = {
        "components": {
            "demo": {
                "files": [{"path": "checkpoint.bin", "size": 4, "sha256": "unused"}]
            }
        }
    }

    assert _assets_complete(root, manifest)
    item.write_bytes(b"123")
    assert not _assets_complete(root, manifest)


def test_managed_write_preserves_user_configuration(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("USER_SETTING=1\n")

    with pytest.raises(SetupError, match="refusing to overwrite"):
        _managed_write(path, MANAGED_HEADER + "GENERATED=1\n")

    assert path.read_text() == "USER_SETTING=1\n"


def test_complexa_environment_uses_absolute_installed_paths(tmp_path: Path) -> None:
    text = _complexa_environment(
        tmp_path / "Complexa",
        tmp_path / "assets",
        tmp_path / "bin/foldseek",
        tmp_path / "bin/mmseqs",
        tmp_path / "BindCraft",
    )

    assert text.startswith(MANAGED_HEADER)
    assert f"LOCAL_CODE_PATH={tmp_path / 'Complexa'}" in text
    assert f"UV_FOLDSEEK_EXEC={tmp_path / 'bin/foldseek'}" in text
    assert f"UV_MMSEQS_EXEC={tmp_path / 'bin/mmseqs'}" in text
    assert f"UV_DSSP_EXEC={tmp_path / 'BindCraft/functions/dssp'}" in text


def test_setup_writes_a_prepare_installation_profile_and_no_env(tmp_path: Path, monkeypatch) -> None:
    """`trex setup` writes the installed backend paths as installation.env, which
    `trex prepare --installation-profile` accepts; it writes no `.env` in the checkout."""
    import trex.setup_installation as setup
    from trex import campaign_entry as ce

    commands = []
    monkeypatch.setattr(setup, "_run", lambda command, **kwargs: commands.append(command))
    root = tmp_path / "T-REX"
    complexa = root / "external/Proteina-Complexa"
    complexa.mkdir(parents=True)
    installed = (complexa / ".venv/bin/python", complexa / ".venv/bin/foldseek", complexa / ".venv/bin/mmseqs")
    paths = {"proteina_complexa": complexa, "bindcraft": root / "external/BindCraft"}

    def configure() -> None:
        setup._configure_runtime(root, tmp_path / "assets", paths, *installed)

    configure()
    profile = root / "installation.env"
    assert profile.read_text().startswith(MANAGED_HEADER)
    assert not (root / ".env").exists()
    values = ce.evaluate_profile(profile)
    assert values == {
        "TREX_COMPLEXA_REPO": str(complexa),
        "TREX_COMPLEXA_PYTHON": str(installed[0]),
        "TREX_LEGACY_COMPLEXA_REPO": str(complexa),
        "TREX_FOLDSEEK_BIN": str(installed[1]),
        "TREX_MMSEQS_BIN": str(installed[2]),
        "TREX_BINDCRAFT2_REPO": str(tmp_path / "BindCraft2-d502f19a"),
        "TREX_BINDCRAFT2_PYTHON": str(tmp_path / "BindCraft2-d502f19a/.venv/bin/python"),
        "TREX_BINDCRAFT2_AF2_PARAMS": str(tmp_path / "assets/checkpoints/af2"),
        "TMPDIR": "/tmp",
    }
    # The run-owned key check of `trex prepare`.
    assert not [key for key in values
                if key in ce.PREPARED_ENV | ce._execution_env_keys() | ce.UNAUTHORED_POLICY_ENV
                or key.startswith(ce.UNAUTHORED_POLICY_PREFIXES)]

    # A rerun regenerates the managed file; a user-authored file is never overwritten.
    profile.write_text(MANAGED_HEADER + "TREX_COMPLEXA_REPO=/stale\n")
    configure()
    assert ce.evaluate_profile(profile) == values
    profile.write_text("TREX_COMPLEXA_REPO=/mine\n")
    with pytest.raises(SetupError, match="refusing to overwrite"):
        configure()
    assert profile.read_text() == "TREX_COMPLEXA_REPO=/mine\n"


@pytest.mark.parametrize("with_qwen", [False, True])
def test_setup_downloads_the_core_assets_and_applies_the_overlay_last(tmp_path: Path, monkeypatch, with_qwen) -> None:
    import trex.runtime_overlays as overlays
    import trex.setup_installation as setup

    root = Path(__file__).resolve().parents[2]
    steps = []
    complexa = tmp_path / "external/Proteina-Complexa"
    monkeypatch.setattr(setup, "_require_source_checkout", lambda root: None)
    monkeypatch.setattr(setup, "_require_host_tools", lambda uv: None)
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/bin/uv")
    monkeypatch.setattr(setup, "_prepare_sources", lambda root, stack: steps.append("sources") or {
        "proteina_complexa": complexa, "foldseek": tmp_path / "f", "mmseqs2": tmp_path / "m"})
    monkeypatch.setattr(setup, "_prepare_assets", lambda root, asset_root, paths, components, asset_zip:
                        steps.append((components, asset_zip)))
    monkeypatch.setattr(setup, "_install_serving", lambda root, uv: steps.append("serving"))
    monkeypatch.setattr(setup, "_install_complexa", lambda root, uv, repo: steps.append("complexa"))
    monkeypatch.setattr(setup, "_install_tool", lambda *a: steps.append("tool"))
    monkeypatch.setattr(setup, "_configure_runtime", lambda *a: steps.append("configure"))
    monkeypatch.setattr(overlays, "apply_overlay", lambda name, checkout: steps.append(("overlay", name, checkout)) or "applied")
    monkeypatch.setattr(setup, "_cuda_home", lambda cuda_home: tmp_path / "cuda")
    monkeypatch.setattr(setup, "_install_default_pool", lambda root, assets, cuda: steps.append(("plugins", cuda)))
    setup.setup_installation(root=root, asset_root=tmp_path / "assets", asset_zip=None, jobs=1, with_qwen=with_qwen)
    components, asset_zip = steps[1]
    core = ["af2", "proteinmpnn", "targets", "documentation", "complexa"]
    assert components == core + ["qwen"] * with_qwen and asset_zip is None
    assert steps[-3:] == ["configure", ("overlay", "proteina_complexa", complexa), ("plugins", tmp_path / "cuda")]


def test_setup_fetches_from_upstream_or_imports_a_mirror_zip(tmp_path: Path, monkeypatch) -> None:
    import trex.setup_installation as setup

    root = Path(__file__).resolve().parents[2]
    commands = []
    monkeypatch.setattr(setup, "_run", lambda command, **kwargs: commands.append([str(c) for c in command]))
    paths = {"proteina_complexa": tmp_path / "complexa"}
    setup._prepare_assets(root, tmp_path / "assets", paths, components=["complexa", "qwen"], asset_zip=None)
    assert commands[0][2:] == ["fetch", "--root", str(tmp_path / "assets"),
                               "--component", "complexa", "--component", "qwen"]
    commands.clear()
    setup._prepare_assets(root, tmp_path / "assets", paths, components=["complexa"], asset_zip=tmp_path / "m.zip")
    assert commands[0][2:5] == ["import-zip", "--root", str(tmp_path / "assets")]
    assert commands[0][-2:] == ["--component", "complexa"]
    assert commands[-1][2] == "configure"


def test_complexa_setup_rerun_accepts_only_the_fully_applied_overlay(tmp_path: Path, monkeypatch) -> None:
    import importlib.util
    import json
    import subprocess

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("setup_complexa_env", root / "scripts/setup_complexa_env.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import trex.runtime_overlays as overlays

    files = sorted(overlays.overlay_files("proteina_complexa"))
    changed = {"value": files}
    applied = {"value": True}
    profile = json.loads((root / "config/reproducibility/complexa_environment.json").read_text())

    def run(command, **kwargs):
        if command[3] == "rev-parse":
            return subprocess.CompletedProcess(command, 0, stdout=profile["git_commit"] + "\n")
        if command[3] == "diff":
            return subprocess.CompletedProcess(command, 0, stdout="\n".join(changed["value"]))
        raise AssertionError(command)

    monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(overlays, "overlay_applied", lambda name, checkout: applied["value"])
    (tmp_path / "pyproject.toml").write_bytes(b"patched")
    monkeypatch.setattr(module.hashlib, "sha256", lambda data: type("H", (), {
        "hexdigest": lambda self: profile["patched_pyproject_sha256"]})())
    module.prepare_source(tmp_path, profile)  # overlay fully applied: accepted
    applied["value"] = False
    with pytest.raises(ValueError, match="outside dependency metadata"):
        module.prepare_source(tmp_path, profile)
    applied["value"] = True
    changed["value"] = files + ["src/proteinfoundation/other.py"]
    with pytest.raises(ValueError, match="outside dependency metadata"):
        module.prepare_source(tmp_path, profile)
