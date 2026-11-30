from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from trex import validation


from trex.tests.fixtures.validation import _ONE_RESIDUE_PDB  # noqa: F401


def test_custom_target_works_without_installed_registry(
    tmp_path: Path, monkeypatch
) -> None:
    config = tmp_path / "custom.json"
    pdb = tmp_path / "custom.pdb"
    config.write_text(
        json.dumps(
            {
                "target_id": "custom_001",
                "target_class": "protein",
                "chain_ids": ["A"],
                "hotspots": ["A1"],
                "panel_size": 8,
            }
        )
    )
    pdb.write_text(_ONE_RESIDUE_PDB)
    monkeypatch.setattr(validation, "TARGET_REGISTRY", tmp_path / "missing.json")

    checks = validation.validate_install(
        target="custom",
        enabled_families=(),
        target_config=config,
        target_pdb=pdb,
    )

    assert not [check for check in checks if check.required and not check.passed]
    assert any(
        check.name == "target registry" and check.status == "warn" for check in checks
    )


def test_registered_target_without_registry_fails_cleanly(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(validation, "TARGET_REGISTRY", tmp_path / "missing.json")

    checks = validation.validate_install(target="cd45", enabled_families=())

    assert checks[0].name == "target registry"
    assert checks[0].status == "fail"
    assert "source checkout" in checks[0].detail


def test_require_model_is_fatal_without_subscription(monkeypatch) -> None:
    def missing_auth():
        raise RuntimeError("subscription unavailable")
    monkeypatch.setattr("trex.llm.claude_cli_client.cli_metadata", missing_auth)
    # Claude Code CLI is an explicit model choice; the public default is
    # the original local-Qwen check.
    monkeypatch.setenv("TREX_LLM_MODEL", "claude-cli/claude-opus-5")

    checks = validation.validate_install(
        target="cd45",
        enabled_families=(),
        require_model=True,
        verify_asset_hash=False,
    )

    failures = [check for check in checks if check.required and check.status == "fail"]
    assert any(check.name == "decision model availability" for check in failures)


def test_validation_json_output_is_versioned(monkeypatch, capsys) -> None:
    monkeypatch.setattr(validation, "validate_install", lambda **_kwargs: [])

    assert validation.main(["--target", "test", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == 'trex.installation-validation'
    assert payload["failure_count"] == 0
    assert payload["checks"] == []


@pytest.mark.parametrize(
    "variant",
    ["equivalent", "historical", "dirty", "changed_tree", "unlisted", "no_trees"],
)
def test_community_revision_requires_equivalent_source(tmp_path, monkeypatch, variant):
    checkout = tmp_path / "community"
    checkout.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=checkout, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    source = checkout / "community_models/colabdesign"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("version = 1\n")
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-qm",
        "source",
    )
    historical = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD:community_models/colabdesign")
    (checkout / "README.md").write_text("Public checkout\n")
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-qm",
        "docs",
    )
    public = git("rev-parse", "HEAD")
    if variant == "historical":
        git("checkout", "-q", historical)
    elif variant == "dirty":
        (source / "__init__.py").write_text("version = 2\n")
    component = {
        "git_commit": historical,
        "equivalent_git_commits": [] if variant == "unlisted" else [public],
        "equivalent_source_trees": {}
        if variant == "no_trees"
        else {
            "community_models/colabdesign": "0" * 40
            if variant == "changed_tree"
            else tree,
        },
    }
    stack = tmp_path / "stack.json"
    stack.write_text(
        json.dumps({"components": {"proteina_complexa_community": component}})
    )
    monkeypatch.setattr(validation, "selected_stack_path", lambda: stack)
    monkeypatch.setattr(
        validation, "_target_checks", lambda *a, **kw: ([], None, None, None)
    )
    monkeypatch.setenv("TREX_LEGACY_COMPLEXA_REPO", str(checkout))
    checks = validation.validate_install(
        target="test",
        enabled_families=("proteinmpnn_redesign",),
        verify_backend_revisions=True,
    )
    revision = next(
        check
        for check in checks
        if check.name == "proteina_complexa_community revision"
    )
    assert revision.passed == (variant in {"equivalent", "historical"})
    if variant == "equivalent":
        assert "identical declared source trees" in revision.detail


def test_mmseqs_is_required_for_a_full_backend_preflight(
    tmp_path: Path, monkeypatch
) -> None:
    foldseek = tmp_path / "foldseek"
    foldseek.write_text("#!/bin/sh\nexit 0\n")
    foldseek.chmod(0o755)
    monkeypatch.setattr(
        validation, "_target_checks", lambda *args, **kwargs: ([], None, None, None)
    )
    monkeypatch.setenv("TREX_FOLDSEEK_BIN", str(foldseek))
    monkeypatch.delenv("TREX_MMSEQS_BIN", raising=False)
    monkeypatch.setenv("PATH", "")

    checks = validation.validate_install(
        target="test", enabled_families=(), require_backends=True
    )

    mmseqs = next(check for check in checks if check.name == "MMseqs2 executable")
    assert mmseqs.required
    assert mmseqs.status == "fail"


def test_recorded_tool_versions_are_checked(tmp_path: Path, monkeypatch) -> None:
    foldseek_revision = "foldseek-recorded-revision"
    mmseqs_revision = "mmseqs-recorded-revision"
    executables = {}
    for name, revision in (
        ("foldseek", foldseek_revision),
        ("mmseqs", mmseqs_revision),
    ):
        executable = tmp_path / name
        executable.write_text(f"#!/bin/sh\necho {revision}\n")
        executable.chmod(0o755)
        executables[name] = executable
    stack = tmp_path / "stack.json"
    stack.write_text(
        json.dumps(
            {
                "components": {
                    "foldseek": {"version": foldseek_revision},
                    "mmseqs2": {"version": mmseqs_revision},
                }
            }
        )
    )
    monkeypatch.setattr(
        validation, "_target_checks", lambda *args, **kwargs: ([], None, None, None)
    )
    monkeypatch.setattr(validation, "selected_stack_path", lambda: stack)
    monkeypatch.setenv("TREX_FOLDSEEK_BIN", str(executables["foldseek"]))
    monkeypatch.setenv("TREX_MMSEQS_BIN", str(executables["mmseqs"]))

    checks = validation.validate_install(
        target="test",
        enabled_families=(),
        require_backends=True,
        verify_backend_revisions=True,
    )

    assert (
        next(check for check in checks if check.name == "Foldseek version").status
        == "ok"
    )
    assert (
        next(check for check in checks if check.name == "MMseqs2 version").status
        == "ok"
    )


def test_model_preflight_requires_serving_controller_python(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        validation, "_target_checks", lambda *args, **kwargs: ([], None, None, None)
    )
    monkeypatch.delenv("TREX_CONTROLLER_PYTHON", raising=False)

    # Explicit Claude Code CLI opt-in keeps the CPU-controller check.
    monkeypatch.setenv("TREX_LLM_MODEL", "claude-cli/claude-opus-5")
    monkeypatch.setenv("TREX_CONTROLLER_PYTHON", str(tmp_path / "missing-python"))
    monkeypatch.setattr("trex.llm.claude_cli_client.cli_metadata",
                        lambda: {"cli_version": "x", "auth_method": "oauth", "binary": "claude"})
    checks = validation.validate_install(
        target="test", enabled_families=(), require_model=True
    )
    controller = next(
        check for check in checks if check.name == "campaign controller Python"
    )
    assert controller.status == "fail"
