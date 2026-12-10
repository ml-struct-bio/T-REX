"""Public CLI commands preserve the campaign contract and launcher inputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from trex.campaign.config import load_campaign
from trex.cli import main
from trex.targets import resolve_target
from trex.tests.fixtures.campaign_interface import _campaign_file
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401


from trex.tests.fixtures.public_cli import _ONE_RESIDUE_PDB, _custom_campaign  # noqa: F401


def test_design_alias_runs_the_existing_read_only_path(tmp_path: Path, bridge) -> None:
    archive = tmp_path / "runs/campaign-a"
    source = _campaign_file(tmp_path, simple_controller=bridge)

    assert main(["design", str(source), "--dry-run"]) == 0
    assert not archive.exists()


def test_registered_target_accepts_bundle_or_targets_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    config_dir = repo / "config" / "targets"
    config_dir.mkdir(parents=True)
    (config_dir / "registry.json").write_text(
        json.dumps(
            {
                'schema': 'trex.target-registry',
                "targets": {
                    "demo": {
                        "config": "demo.json",
                        "pdb": "bindcraft_targets/demo.pdb",
                        "target_id": "demo_001",
                    }
                },
            }
        )
    )
    (config_dir / "demo.json").write_text(json.dumps({"target_id": "demo_001"}))
    bundle = tmp_path / "T-REX-assets"
    pdb = bundle / "targets" / "bindcraft_targets" / "demo.pdb"
    pdb.parent.mkdir(parents=True)
    pdb.write_text(_ONE_RESIDUE_PDB)

    from_bundle = resolve_target("demo", repo_root=repo, asset_root=bundle)
    from_targets = resolve_target("demo", repo_root=repo, asset_root=bundle / "targets")

    assert from_bundle.pdb_path == pdb.resolve()
    assert from_targets.pdb_path == pdb.resolve()


def test_export_infers_target_from_latest_evidence(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from trex import public_cli

    archive = tmp_path / "archive"
    archive.mkdir()
    captured: list[str] = []
    monkeypatch.setattr(
        public_cli,
        "collect_campaign_status",
        lambda _: SimpleNamespace(
            campaign_input=None,
            latest_evidence={"target_id": "target_from_evidence"},
        ),
    )
    monkeypatch.setattr(
        public_cli,
        "export_main",
        lambda argv: captured.extend(argv) or 0,
    )
    args = SimpleNamespace(
        archive_root=archive,
        target_id=None,
        n=10,
        out_dir=None,
        foldseek_binary="foldseek",
        mmseqs_binary="mmseqs",
        no_copy=False,
        no_dedup=False,
        allow_missing_structure=False,
        overwrite=False,
    )

    assert public_cli._export(args) == 0
    assert captured[captured.index("--target-id") + 1] == "target_from_evidence"
    # The default output lies beside the archive, never inside it.
    assert captured[captured.index("--out-dir") + 1] == str(tmp_path / "archive_best10_export")


def test_setup_command_delegates_one_shot_install(tmp_path: Path, monkeypatch) -> None:
    from trex import public_cli

    captured = {}
    monkeypatch.setattr(public_cli, "_repository_root", lambda: tmp_path / "repo")
    monkeypatch.setattr(
        public_cli,
        "setup_installation",
        lambda **kwargs: captured.update(kwargs),
    )

    assert (
        main(
            [
                "setup",
                "--asset-root",
                str(tmp_path / "assets"),
                "--asset-zip",
                str(tmp_path / "assets.zip"),
                "--jobs",
                "3",
                "--cuda-home",
                str(tmp_path / "cuda"),
            ]
        )
        == 0
    )
    assert captured["root"] == tmp_path / "repo"
    assert captured["asset_root"] == tmp_path / "assets"
    assert captured["asset_zip"] == tmp_path / "assets.zip"
    assert captured["jobs"] == 3
    assert captured["cuda_home"] == tmp_path / "cuda"


def test_design_on_an_authoring_template_points_to_prepare(tmp_path: Path, capsys) -> None:
    source = _custom_campaign(tmp_path)
    payload = yaml.safe_load(source.read_text())
    payload.pop("execution")  # an authoring template: no prepared tranche config
    source.write_text(yaml.safe_dump(payload, sort_keys=False))
    assert main(["design", str(source), "--dry-run"]) == 2
    err = capsys.readouterr().err
    assert "trex prepare" in err and "launch.sbatch" in err
    assert not (tmp_path / "archive").exists()


@pytest.mark.parametrize("relative_path", [
    "examples/publication_campaign/campaign.yaml",
])
def test_design_redirects_shipped_authoring_inputs(relative_path, capsys):
    source = Path(__file__).resolve().parents[2] / relative_path
    assert main(["design", str(source), "--dry-run"]) == 2
    message = capsys.readouterr().err
    assert "trex prepare" in message and "launch.sbatch" in message


@pytest.mark.parametrize(("document", "error"), [
    ("[]", "campaign config.schema"),
    ("schema: unknown", "campaign config.schema"),
    ("schema: trex.campaign\nexecution: {unknown_setting: true}", "execution must contain only supported execution settings"),
    ("schema: trex.campaign\nexecution: false", "execution must contain only supported execution settings"),
    ("schema: trex.campaign\nexecution: {tranche_config_path: false}", "tranche_config_path must be a nonempty path"),
])
def test_design_reports_invalid_campaign_input(tmp_path, capsys, document, error):
    source = tmp_path / "campaign.yaml"
    source.write_text(document)
    assert main(["design", str(source), "--dry-run"]) != 0
    assert error in capsys.readouterr().err


def test_template_only_commands_are_not_registered(capsys) -> None:
    for command in ("init", "check", "submit"):
        with pytest.raises(SystemExit):
            main([command, "campaign.yaml"])
    assert "invalid choice" in capsys.readouterr().err
    for command in ("init", "run"):
        with pytest.raises(SystemExit):
            main(["campaign", command, "campaign.yaml"])
        assert "invalid choice" in capsys.readouterr().err


def test_design_profile_is_only_the_explicit_one(tmp_path: Path, monkeypatch) -> None:
    """`trex design` sources only an explicit --profile (launch.sbatch passes runtime.env);
    a `.env` in the checkout is not read."""
    from trex import public_cli
    from trex.campaign.config import ConfigError

    monkeypatch.setattr(public_cli, "_repository_root", lambda: tmp_path)
    (tmp_path / ".env").write_text("TREX_FROM_CHECKOUT_ENV=1\n")
    assert public_cli._profile_environment(None) == {}
    profile = tmp_path / "runtime.env"
    profile.write_text("TREX_FROM_PROFILE=1\n")
    assert public_cli._profile_environment(profile)["TREX_FROM_PROFILE"] == "1"
    with pytest.raises(ConfigError, match="installation profile not found") as missing:
        public_cli._profile_environment(tmp_path / "absent.env")
    assert ".env.example" not in str(missing.value)
