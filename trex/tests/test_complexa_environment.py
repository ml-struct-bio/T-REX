"""Dependency installation guards and transitive-extra checks, without model execution."""
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
from packaging.markers import default_environment

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


setup = load_script("setup_complexa_env")
check = load_script("check_complexa_env")


class Distribution:
    def __init__(self, name, version, requires=()):
        self.metadata = {"Name": name}
        self.version = version
        self.requires = list(requires)


def test_dependency_check_follows_required_extras():
    packages = [
        Distribution("app", "1.0", ["engine[gpu]>=1"]),
        Distribution("engine", "1.0", ['cuda-helper>=2; extra == "gpu"']),
    ]
    assert check.dependency_errors(packages, default_environment()) == [
        'engine: missing cuda-helper>=2; extra == "gpu"'
    ]
    packages.append(Distribution("cuda-helper", "2.0"))
    assert check.dependency_errors(packages, default_environment()) == []


def test_dependency_check_reports_version_conflict_and_ignores_inactive_extra():
    packages = [
        Distribution("engine", "1.0", ["numpy<2", 'missing-docs; extra == "docs"']),
        Distribution("numpy", "2.4.3"),
    ]
    assert check.dependency_errors(packages, default_environment()) == [
        "engine: requires numpy<2; installed 2.4.3"
    ]


def test_unmarked_existing_environment_is_preserved(tmp_path):
    environment = tmp_path / "working-env"
    environment.mkdir()
    marker = environment / "keep.txt"
    marker.write_text("existing work")
    with pytest.raises(ValueError, match="preserved"):
        setup.check_destination(environment, tmp_path / "repo")
    assert marker.read_text() == "existing work"


def test_environment_cannot_be_reused_for_different_source(tmp_path):
    environment = tmp_path / "env"
    environment.mkdir()
    (environment / setup.MARKER).write_text(
        json.dumps({"repository": str(tmp_path / "other")})
    )
    with pytest.raises(ValueError, match="different"):
        setup.check_destination(environment, tmp_path / "repo")


def test_environment_symlink_is_rejected(tmp_path):
    environment = tmp_path / "env"
    environment.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        setup.check_destination(environment, tmp_path / "repo")


def test_profile_lock_and_metadata_patch_match_published_hashes():
    profile = json.loads(setup.PROFILE.read_text())
    setup.checked_bytes(ROOT / profile["lock"], profile["lock_sha256"])
    patch = setup.checked_bytes(
        ROOT / profile["dependency_patch"], profile["dependency_patch_sha256"]
    ).decode()
    assert [x for x in patch.splitlines() if x.startswith("+++ ")] == [
        "+++ b/pyproject.toml"
    ]
    changed = [
        x
        for x in patch.splitlines()
        if x.startswith(("+", "-")) and not x.startswith(("+++", "---"))
    ]
    assert len(changed) == 4
    assert all("einops==" in x or "scipy==" in x for x in changed)


def test_corrupt_profile_artifact_is_rejected(tmp_path):
    artifact = tmp_path / "lock"
    artifact.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        setup.checked_bytes(artifact, hashlib.sha256(b"expected").hexdigest())


def test_source_check_works_without_lfs_but_rejects_modified_code(tmp_path):
    repository = tmp_path / "backend"
    repository.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repository), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    git("init")
    # Fixture creation must not depend on the host's installed git-lfs.
    # The missing required filter is installed below, for the actual assertion.
    git("config", "filter.lfs.process", "")
    git("config", "filter.lfs.clean", "")
    git("config", "filter.lfs.smudge", "")
    git("config", "filter.lfs.required", "false")
    (repository / ".gitattributes").write_text("dataset.csv filter=lfs -text\n")
    (repository / "dataset.csv").write_text("original data\n")
    project = repository / "pyproject.toml"
    project.write_text("[project]\nname='fixture'\n")
    source = repository / "implementation.py"
    source.write_text("VALUE = 1\n")
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "Fixture",
    )
    git("config", "filter.lfs.process", "definitely-missing-git-lfs")
    git("config", "filter.lfs.required", "true")
    (repository / "dataset.csv").write_text("materialized dataset contents\n")
    profile = {
        "git_commit": git("rev-parse", "HEAD").stdout.strip(),
        "patched_pyproject_sha256": hashlib.sha256(project.read_bytes()).hexdigest(),
    }
    setup.prepare_source(repository, profile)
    source.write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="Tracked backend changes"):
        setup.prepare_source(repository, profile)


def _overlaid_backend(tmp_path, monkeypatch):
    """A git checkout with the dependency patch and a two-file overlay (one edit, one new file)."""
    repository = tmp_path / "backend"
    repository.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repository), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init")
    (repository / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    (repository / "reward.py").write_text("EVENTS = False\n")
    (repository / "other.py").write_text("VALUE = 1\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "Fixture")
    after = {"reward.py": "EVENTS = True\n", "events.py": "def record(event):\n    return event\n"}

    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()
    manifest = tmp_path / "runtime_overlays.json"
    manifest.write_text(json.dumps({"schema_version": 1, "overlays": {"proteina_complexa": {
        "base_commit": git("rev-parse", "HEAD"), "patch": "fixture.patch", "patch_sha256": sha(""),
        "files": {"reward.py": {"before_sha256": sha("EVENTS = False\n"), "after_sha256": sha(after["reward.py"])},
                  "events.py": {"before_sha256": None, "after_sha256": sha(after["events.py"])}}}}}))
    monkeypatch.setattr(check, "OVERLAYS", manifest)
    (repository / "pyproject.toml").write_text("[project]\nname='fixture'\ndependencies=['scipy==1']\n")
    for relative, text in after.items():
        (repository / relative).write_text(text)
    return repository, git("rev-parse", "HEAD")


def test_source_check_accepts_the_complete_runtime_overlay(tmp_path, monkeypatch):
    repository, head = _overlaid_backend(tmp_path, monkeypatch)
    assert check.overlay_files(repository, head) == {"reward.py", "events.py"}
    assert check.unexpected_source_changes(repository, head) == []


def test_source_check_rejects_a_tracked_change_beyond_the_overlay(tmp_path, monkeypatch):
    repository, head = _overlaid_backend(tmp_path, monkeypatch)
    (repository / "other.py").write_text("VALUE = 2\n")
    assert check.unexpected_source_changes(repository, head) == ["other.py"]


@pytest.mark.parametrize("edited", ["reward.py", "events.py"])
def test_source_check_rejects_an_overlay_file_with_a_wrong_hash(tmp_path, monkeypatch, edited):
    # An edited overlay file (tracked, or added by the overlay) leaves the overlay incomplete,
    # so its tracked edit is no longer accepted.
    repository, head = _overlaid_backend(tmp_path, monkeypatch)
    (repository / edited).write_text("EDITED = True\n")
    assert check.overlay_files(repository, head) == set()
    assert check.unexpected_source_changes(repository, head) == ["reward.py"]
