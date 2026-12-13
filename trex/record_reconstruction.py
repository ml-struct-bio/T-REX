"""Nested-dataclass reconstruction of archived JSON rows.

``trex.archive`` re-exports these names; they live here so that
modules that only rebuild rows (``trex.proton.registry``) do not import the archive
writer and, through its controller-error redaction, the LLM package.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, is_dataclass
from functools import lru_cache
from typing import Any

#: Removed fields that rows written by earlier versions still carry; reading drops them.
RETIRED_FIELDS = {"EvidenceSummary": frozenset({
    "duplicate_fraction", "top_bin_share", "top_bin_sample_count", "foldseek_archive_status",
    "foldseek_archive_coverage", "foldseek_archive_result_scope", "whole_archive_structure_dedup_scope",
    "whole_archive_structure_dedup_fallback_count"})}


def _inner_dataclass(ftype_str: str) -> type | None:
    """Resolve nested schema dataclasses from string annotations.

    Supports list[T], dict[str, T], T | None, and T without evaluating annotations.
    """
    if not isinstance(ftype_str, str):
        return None
    from . import schemas as _schemas

    def _resolve(name: str) -> type | None:
        cand = getattr(_schemas, name.strip(), None)
        if isinstance(cand, type) and is_dataclass(cand):
            return cand
        return None

    s = ftype_str.strip()
    # strip outer Optional / "| None" wrappers
    if "|" in s and not s.startswith("list[") and not s.startswith("dict["):
        first = s.split("|")[0].strip()
        res = _resolve(first)
        if res is not None:
            return res

    if s.startswith("list[") and s.endswith("]"):
        inner = s[len("list[") : -1].strip()
        if "|" in inner:
            inner = inner.split("|")[0].strip()
        return _resolve(inner)

    if s.startswith("dict[") and s.endswith("]"):
        inner = s[len("dict[") : -1].strip()
        # dict[K, V] — extract V (last comma at top level)
        depth = 0
        comma_idx = -1
        for i, ch in enumerate(inner):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            elif ch == "," and depth == 0:
                comma_idx = i
        if comma_idx >= 0:
            v = inner[comma_idx + 1 :].strip()
            if "|" in v:
                v = v.split("|")[0].strip()
            return _resolve(v)

    # Bare dataclass name
    return _resolve(s)


def _wrapper_kind(ftype_str: str) -> str:
    """Return list, dict, or single from the annotation to disambiguate empty containers."""
    if not isinstance(ftype_str, str):
        return "single"
    s = ftype_str.strip()
    if s.startswith("list["):
        return "list"
    if s.startswith("dict["):
        return "dict"
    return "single"


@lru_cache(maxsize=None)
def _reconstruction_plan(cls: type) -> tuple[tuple[str, type | None, str], ...]:
    """Cached nested-dataclass metadata for hot archive reads."""
    if not is_dataclass(cls):
        return ()
    return tuple(
        (fld.name, _inner_dataclass(fld.type), _wrapper_kind(fld.type))
        for fld in fields(cls)
    )


def _reconstruct(cls: type, value: Any) -> Any:
    """Reconstruct nested dataclasses, including lists, mappings, and single instances."""
    if value is None:
        return None
    if not is_dataclass(cls):
        return value
    if not isinstance(value, dict):
        return value
    from .schemas import (HypothesisCard, hypothesis_record_type,
                          RouteValueSummary, WorkerProcessIdentity)
    from .identity import RecordRef
    if cls is RecordRef:
        return RecordRef.from_json(value)
    if cls is HypothesisCard:
        cls = hypothesis_record_type(value)
    retired = RETIRED_FIELDS.get(cls.__name__)
    if retired and not retired.isdisjoint(value):
        value = {key: item for key, item in value.items() if key not in retired}
    unknown = set(value) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unexpected {cls.__name__} fields: {sorted(unknown)}")
    if cls is WorkerProcessIdentity:
        # Current launches can observe a partial identity; absence is not null.
        identity = cls(**value)
        return identity if set(value) == {item.name for item in fields(cls)} else deepcopy(value)
    kwargs: dict[str, Any] = {}
    for field_name, inner_dc, kind in _reconstruction_plan(cls):
        if field_name not in value:
            continue
        raw = value[field_name]
        if inner_dc is not None:
            if isinstance(raw, list):
                kwargs[field_name] = [
                    _reconstruct(inner_dc, item) if isinstance(item, dict) else item
                    for item in raw
                ]
            elif isinstance(raw, dict):
                # Use the annotation to distinguish an empty mapping from a single
                # dataclass.
                if kind == "dict":
                    kwargs[field_name] = {
                        k: _reconstruct(inner_dc, v) if isinstance(v, dict) else v
                        for k, v in raw.items()
                    }
                else:
                    kwargs[field_name] = _reconstruct(inner_dc, raw)
            else:
                kwargs[field_name] = raw
        else:
            kwargs[field_name] = raw
    record = cls(**kwargs)
    optional_block = {RouteValueSummary: "feedback"}.get(cls)
    if optional_block in value and value[optional_block] is None:
        # Keep constructor checks, then preserve recorded null rather than typed absence.
        return deepcopy(value)
    return record
