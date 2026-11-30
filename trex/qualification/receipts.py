"""Bind and check the sources a qualification receipt certifies.

New receipts carry ``source_closure`` (trex.closure.v1). The verifier recomputes
the closure from the recorded roots and data and requires the listed sources to
equal that closure with unchanged hashes. Receipts without ``source_closure`` are
checked file by file by each verifier.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from . import closure


#: Modules whose dynamic imports load configured plugin packages. Plugin code is
#: bound by declaring the plugin package as roots (see scopes), so these entries
#: are recorded in the closure but do not block binding.
PLUGIN_LOADER_MODULES = frozenset({"trex.backend_extensions", "trex.methods.catalog"})


def bind(repo_root: Path, roots, data=()) -> tuple[dict, dict]:
    """Return ``(sources, source_closure)`` for a new receipt."""
    bound = closure.compute(repo_root, roots, data=data)
    blocking = [entry for entry in bound.unresolved if entry.split(":", 1)[0] not in PLUGIN_LOADER_MODULES]
    if blocking:
        raise ValueError("Qualification closure has unresolved dynamic imports: " + ", ".join(blocking))
    return dict(bound.files), bound.as_record()


def has_closure(receipt: Mapping) -> bool:
    return receipt.get("source_closure") is not None


def verify_closure(receipt: Mapping, *, sources_key: str, repo_root: Path) -> None:
    """Raise ValueError unless the recorded closure and the listed sources are unchanged."""
    sources = receipt.get(sources_key)
    try:
        bound = closure.verify(repo_root, receipt["source_closure"])
    except closure.ClosureError as exc:
        raise ValueError(f"Native adapter source differs from qualification: {exc}") from None
    if not isinstance(sources, Mapping) or dict(sources) != dict(bound.files):
        raise ValueError(f"Qualification {sources_key} differ from the recorded source closure")
