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
