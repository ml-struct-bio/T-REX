"""Release packaging: what the wheel and the source distribution must carry, plugin licences, and the
two-way mirror between ``config/`` and ``trex/data/config/``."""
from __future__ import annotations

import fnmatch
import importlib.util
import zipfile
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"trex_release_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _package_data_globs() -> list[str]:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return project["tool"]["setuptools"]["package-data"]["trex"]


def _matches(relative: str, pattern: str) -> bool:
    parts, globs = PurePosixPath(relative).parts, PurePosixPath(pattern).parts
    return len(parts) == len(globs) and all(fnmatch.fnmatchcase(p, g) for p, g in zip(parts, globs))


def test_every_packaged_data_file_matches_a_package_data_glob():
    distribution = _script("check_distribution")
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout: the tracked tree is unknown")
    globs = _package_data_globs()
    tracked = distribution.source_files(ROOT, ("trex/data",))
    assert "trex/data/config/trex/observation_protocols_v2.json" in tracked
    unshipped = [path for path in tracked
                 if not any(_matches(path[len("trex/"):], pattern) for pattern in globs)]
    assert unshipped == []


def test_every_plugin_carries_the_project_licence():
    licence = (ROOT / "LICENSE").read_bytes()
    plugins = sorted(path for path in (ROOT / "plugins").iterdir() if (path / "pyproject.toml").is_file())
    assert plugins
    assert [p.name for p in plugins if not (p / "LICENSE").is_file() or (p / "LICENSE").read_bytes() != licence] == []


def test_the_source_distribution_requires_plugins_lock_and_every_test_fixture():
    distribution = _script("check_distribution")
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout: the tracked tree is unknown")
    required = set(distribution.source_files(ROOT, distribution.SDIST_REQUIRED))
    assert {"uv.lock", "LICENSE", "trex/tests/fixtures/snapshots/release/cd45_suonly.txt",
            "trex/tests/fixtures/target_frame_proton_profile_reference.json"} <= required
    assert {f"plugins/{p.name}/LICENSE" for p in (ROOT / "plugins").iterdir() if p.is_dir()} <= required
    assert not any(path.startswith("trex/tests/") for path in
                   distribution.source_files(ROOT, distribution.WHEEL_REQUIRED))


def test_a_distribution_missing_a_required_file_is_refused(tmp_path):
    distribution = _script("check_distribution")
    wheel = tmp_path / "trex_binder_design-0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("trex/data/config/a.json", "{}")
    report = distribution.check_distribution(wheel, required=["trex/data/config/a.json"])
    assert report["required_present"] == 1
    with pytest.raises(ValueError, match=r"missing distribution files: \['trex/data/config/goals/b.json'\]"):
        distribution.check_distribution(wheel, required=["trex/data/config/a.json",
                                                         "trex/data/config/goals/b.json"])


def test_the_publication_data_mirror_is_checked_in_both_directions(tmp_path, monkeypatch):
    architecture = _script("check_architecture")
    for relative in ("config/trex/shared.json", "trex/data/config/trex/shared.json",
                     "trex/data/config/trex/package_only.json", "trex/data/docs/all_prompts_snapshot.txt"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("{}")
    monkeypatch.setattr(architecture, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(architecture, "PACKAGE_ONLY_PUBLICATION_DATA", frozenset())
    assert architecture.publication_data_violations() == [
        "packaged publication data without a source copy: config/trex/package_only.json"]
    monkeypatch.setattr(architecture, "PACKAGE_ONLY_PUBLICATION_DATA",
                        frozenset({"config/trex/package_only.json"}))
    assert architecture.publication_data_violations() == []
    (tmp_path / "config/trex/package_only.json").write_text("{}")
    assert architecture.publication_data_violations() == [
        "package-only allowlist entry has a source copy: config/trex/package_only.json"]
    monkeypatch.setattr(architecture, "PACKAGE_ONLY_PUBLICATION_DATA", frozenset({"config/trex/gone.json"}))
    assert "stale package-only allowlist entry (no packaged file): config/trex/gone.json" in (
        architecture.publication_data_violations())
