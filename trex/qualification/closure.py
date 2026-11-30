"""Deterministic import-closure binding for qualification receipts (``trex.closure.v1``).

A qualification receipt should bind exactly the source files that determine what
it qualifies. The closure is computed from declared root modules: every
first-party module reachable through ``import`` statements -- including imports
inside functions, excluding ``if TYPE_CHECKING:`` blocks -- together with the
parent package ``__init__`` files that importing executes, plus explicitly
declared data files.

Verification recomputes the closure from the recorded roots and data and requires
the identical file set with identical SHA-256 values. A new dependency or an edit
to any bound file therefore invalidates the receipt; edits outside the closure
(controller scheduling, prompts, reports) do not.

The analysis is static: nothing is imported or executed. A dynamic import whose
target is not a string literal cannot be resolved and is listed in ``unresolved``
so that a reviewer can declare its target as a root.
"""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

ALGORITHM = "trex.closure.v1"


class ClosureError(ValueError):
    """A root or data file cannot be bound, or a recorded closure no longer matches."""


@dataclass(frozen=True)
class Closure:
    algorithm: str
    roots: tuple[str, ...]
    data: tuple[str, ...]
    files: Mapping[str, str]
    unresolved: tuple[str, ...]

    def as_record(self) -> dict:
        return {"algorithm": self.algorithm, "roots": list(self.roots), "data": list(self.data),
                "files": dict(sorted(self.files.items())), "unresolved": list(self.unresolved)}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first_party_packages(repo_root: Path) -> dict[str, Path]:
    """Top-level importable packages owned by the repository: ``trex`` and plugin sources."""
    repo_root = Path(repo_root)
    packages = {"trex": repo_root / "trex"}
    plugins = repo_root / "plugins"
    if plugins.is_dir():
        for source in sorted(plugins.glob("*/src")):
            for package in sorted(p for p in source.iterdir() if (p / "__init__.py").is_file()):
                if package.name in packages:
                    raise ClosureError(f"Duplicate first-party package name: {package.name}")
                packages[package.name] = package
    return packages


def _module_file(name: str, packages: Mapping[str, Path]) -> Path | None:
    parts = name.split(".")
    base = packages.get(parts[0])
    if base is None:
        return None
    target = base.joinpath(*parts[1:])
    if (target / "__init__.py").is_file():
        return target / "__init__.py"
    if len(parts) > 1 and target.with_suffix(".py").is_file():
        return target.with_suffix(".py")
    return None


def _is_type_checking(test: ast.expr) -> bool:
    return ((isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
            or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"))


def _relative_base(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    if level == 0:
        return name
    parts = module.split(".")
    if not is_package:
        parts = parts[:-1]
    if level - 1 > len(parts) - 1:
        return None
    if level > 1:
        parts = parts[:-(level - 1)]
    base = ".".join(parts)
    return f"{base}.{name}" if name else base


class _Imports(ast.NodeVisitor):
    def __init__(self, module: str, is_package: bool):
        self.module = module
        self.is_package = is_package
        self.names: set[str] = set()
        self.dynamic: set[str] = set()

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking(node.test):
            for statement in node.orelse:
                self.visit(statement)
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.names.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = _relative_base(self.module, self.is_package, node.level, node.module)
        if base is None:
            self.dynamic.add(f"{self.module}:{node.lineno}:relative_import_beyond_top")
            return
        self.names.add(base)
        for alias in node.names:
            if alias.name != "*":
                # A submodule import binds a file; an attribute import resolves to
                # nothing and is ignored when the closure is expanded.
                self.names.add(f"{base}.{alias.name}")

    def visit_Call(self, node: ast.Call) -> None:
        function = node.func
        name = (function.attr if isinstance(function, ast.Attribute)
                else function.id if isinstance(function, ast.Name) else None)
        if name in {"import_module", "__import__"}:
            argument = node.args[0] if node.args else None
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str)\
                    and not argument.value.startswith("."):
                self.names.add(argument.value)
            else:
                self.dynamic.add(f"{self.module}:{node.lineno}:dynamic_import")
        self.generic_visit(node)


def _module_name(file: Path, packages: Mapping[str, Path]) -> tuple[str, bool]:
    for top, base in packages.items():
        try:
            relative = file.relative_to(base)
        except ValueError:
            continue
        parts = [top, *relative.with_suffix("").parts]
        if parts[-1] == "__init__":
            return ".".join(parts[:-1]), True
        return ".".join(parts), False
    raise ClosureError(f"{file} is outside the first-party packages")


def compute(repo_root: Path, roots: Iterable[str], *, data: Iterable[str] = (),
            packages: Mapping[str, Path] | None = None) -> Closure:
    """Bind the import closure of ``roots`` and the declared ``data`` files.

    ``roots`` are dotted module names; ``data`` are repository-relative file paths
    or glob patterns, each of which must match at least one file.
    """
    repo_root = Path(repo_root).resolve()
    packages = dict(packages) if packages is not None else first_party_packages(repo_root)
    roots = tuple(sorted(set(roots)))
    data = tuple(sorted(set(data)))
    if not roots:
        raise ClosureError("A closure needs at least one root module")
    for root in roots:
        if _module_file(root, packages) is None:
            raise ClosureError(f"Unknown root module: {root}")
    seen: dict[str, Path] = {}
    unresolved: set[str] = set()
    pending = list(roots)
    while pending:
        name = pending.pop()
        if name in seen or name.split(".")[0] not in packages:
            continue
        file = _module_file(name, packages)
        if file is None:
            continue
        seen[name] = file
        parts = name.split(".")
        pending.extend(".".join(parts[:index]) for index in range(1, len(parts)))
        module, is_package = _module_name(file, packages)
        visitor = _Imports(module, is_package)
        visitor.visit(ast.parse(file.read_text(encoding="utf-8"), filename=str(file)))
        pending.extend(target for target in visitor.names if target.split(".")[0] in packages)
        unresolved.update(visitor.dynamic)
    files = {str(path.resolve().relative_to(repo_root)): file_sha256(path) for path in seen.values()}
    for pattern in data:
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ClosureError(f"Data path must be repository-relative: {pattern}")
        matches = sorted(p for p in repo_root.glob(pattern) if p.is_file())
        if not matches:
            raise ClosureError(f"Declared data file not found: {pattern}")
        for path in matches:
            files[str(path.relative_to(repo_root))] = file_sha256(path)
    return Closure(algorithm=ALGORITHM, roots=roots, data=data,
                   files=dict(sorted(files.items())), unresolved=tuple(sorted(unresolved)))


def verify(repo_root: Path, record: Mapping) -> Closure:
    """Recompute a recorded closure and require the identical files and hashes."""
    if not isinstance(record, Mapping) or record.get("algorithm") != ALGORITHM:
        raise ClosureError("Unsupported or missing closure algorithm")
    current = compute(repo_root, record.get("roots") or (), data=record.get("data") or ())
    recorded = dict(record.get("files") or {})
    if current.files != recorded:
        added = sorted(set(current.files) - set(recorded))
        removed = sorted(set(recorded) - set(current.files))
        changed = sorted(path for path in set(current.files) & set(recorded)
                         if current.files[path] != recorded[path])
        raise ClosureError("Bound source closure changed: "
                           f"added={added[:5]} removed={removed[:5]} changed={changed[:5]}")
    return current
