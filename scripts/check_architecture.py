#!/usr/bin/env python3
"""Zero-dependency structural and publication-artifact checks."""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
LOWER_LAYER_PACKAGES = ("backends", "evidence", "execution", "tick")
FORBIDDEN_DEPENDENCIES = {"trex.controller", "trex.live_tick"}
PUBLICATION_DATA_DIRECTORIES = (
    "config/targets",
    "config/trex",
    "config/reproducibility",
    "external/patches",
)
# Packaged files with no source-tree copy: runtime data the package alone reads.
PACKAGE_ONLY_PUBLICATION_DATA = frozenset({
    "config/trex/arcrefine_search.json",
    "config/trex/runtime_reference_v1.json",
})


def _absolute_import(module_path: Path, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    relative = module_path.relative_to(REPOSITORY_ROOT).with_suffix("")
    package_parts = list(relative.parts[:-1])
    keep = max(0, len(package_parts) - (node.level - 1))
    prefix = package_parts[:keep]
    if node.module:
        prefix.extend(node.module.split("."))
    return ".".join(prefix)


def dependency_violations() -> list[str]:
    violations: list[str] = []
    for package in LOWER_LAYER_PACKAGES:
        for path in sorted((REPOSITORY_ROOT / "trex" / package).rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            imported: list[tuple[int, str]] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend((node.lineno, alias.name) for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imported.append((node.lineno, _absolute_import(path, node)))
            for line_number, module_name in imported:
                if any(
                    module_name == forbidden or module_name.startswith(forbidden + ".")
                    for forbidden in FORBIDDEN_DEPENDENCIES
                ):
                    relative = path.relative_to(REPOSITORY_ROOT)
                    violations.append(f"{relative}:{line_number}: imports {module_name}")
    return violations


def temporary_artifacts() -> list[str]:
    return sorted(
        str(path.relative_to(REPOSITORY_ROOT))
        for suffix in ("*.orig", "*.rej")
        for path in REPOSITORY_ROOT.rglob(suffix)
    )


def publication_data_violations() -> list[str]:
    violations: list[str] = []
    packaged_root = REPOSITORY_ROOT / "trex" / "data"
    for relative_directory in PUBLICATION_DATA_DIRECTORIES:
        source_directory = REPOSITORY_ROOT / relative_directory
        packaged_directory = packaged_root / relative_directory
        for source_path in sorted(source_directory.glob("*")):
            if not source_path.is_file():
                continue
            packaged_path = packaged_directory / source_path.name
            if not packaged_path.is_file():
                violations.append(f"missing packaged publication data: {relative_directory}/{source_path.name}")
            elif packaged_path.read_bytes() != source_path.read_bytes():
                violations.append(f"stale packaged publication data: {relative_directory}/{source_path.name}")
        # The other direction: a packaged file without its source-tree copy must be allowlisted.
        for packaged_path in sorted(packaged_directory.glob("*")):
            relative = f"{relative_directory}/{packaged_path.name}"
            if (packaged_path.is_file() and not (source_directory / packaged_path.name).is_file()
                    and relative not in PACKAGE_ONLY_PUBLICATION_DATA):
                violations.append(f"packaged publication data without a source copy: {relative}")
    for relative in sorted(PACKAGE_ONLY_PUBLICATION_DATA):
        if not (packaged_root / relative).is_file():
            violations.append(f"stale package-only allowlist entry (no packaged file): {relative}")
        elif (REPOSITORY_ROOT / relative).is_file():
            violations.append(f"package-only allowlist entry has a source copy: {relative}")
    if not (packaged_root / "docs" / "all_prompts_snapshot.txt").is_file():
        violations.append("missing packaged publication data: docs/all_prompts_snapshot.txt")
    return violations


def _snapshot_discovery() -> dict[str, str]:
    """Plugin discovery the checked-in prompt snapshot is rendered with (scripts/all_prompts.py)."""
    spec = importlib.util.spec_from_file_location(
        "trex_docs_all_prompts", REPOSITORY_ROOT / "scripts" / "all_prompts.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.SNAPSHOT_DISCOVERY)


def main() -> int:
    errors = dependency_violations()
    errors.extend(publication_data_violations())
    errors.extend(f"temporary patch artifact: {path}" for path in temporary_artifacts())

    os.environ.pop("TREX_CROSS_CAMPAIGN_MEMORY", None)
    # Render with the snapshot's own plugin set, not whichever plugins are installed.
    os.environ.update(_snapshot_discovery())
    from trex.prompt_catalog import render_prompt_catalog

    prompt_snapshot = REPOSITORY_ROOT / "trex" / "data" / "docs" / "all_prompts_snapshot.txt"
    expected_prompt_snapshot = render_prompt_catalog(
        ("planner", "supervisor", "critic")
    )
    if not prompt_snapshot.is_file():
        errors.append(f"missing prompt snapshot: {prompt_snapshot}")
    elif prompt_snapshot.read_text() != expected_prompt_snapshot:
        errors.append(
            "trex/data/docs/all_prompts_snapshot.txt is stale; regenerate with "
            "python scripts/all_prompts.py > trex/data/docs/all_prompts_snapshot.txt"
        )

    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print(
        "Architecture checks passed: dependency direction, publication data, "
        "prompt snapshot, and patch-artifact hygiene."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
