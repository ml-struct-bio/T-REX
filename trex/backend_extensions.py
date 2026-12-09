"""Operator-installed backend adapters for T-REX.

Adapters extend the deterministic action surface; they are trusted Python code
installed by the operator, never code or shell text supplied by the LLM. The
built-in publication backends use their frozen controller paths.
Third-party adapters are deliberately diagnostic-only and must pass through
the canonical score-conversion route before they can receive strict/SU credit.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
from functools import partial
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .methods.capability import Capability
from .output_parsers import ParserContext
from .schemas import ActionCandidate, ResultRecord, TargetConstraint


BACKEND_ENTRY_POINT_GROUP = "trex.backends"
_FAMILY_RE = re.compile(r"[a-z][a-z0-9_]{1,63}")
_CACHE_KEY: tuple[str | None, ...] | None = None
_CACHE: dict[str, "BackendAdapter"] | None = None
_ORIGINS: dict[str, str] | None = None  # family -> provider origin of the cached load


@dataclass(frozen=True)
class BackendLaunchContext:
    """Validated controller context available to an adapter command builder."""

    candidate: ActionCandidate
    output_root: Path
    target: TargetConstraint
    target_pdb: Path
    gpu_id: str
    length_range: tuple[int, int]
    parent_pdb: Path | None = None
    parent_result_id: str = ""
    target_chains_csv: str = ""
    binder_chain: str = ""
    campaign_seed: int = 0


@dataclass(frozen=True)
class BackendCommand:
    """A direct argv launch; shell command strings are intentionally unsupported."""

    argv: Sequence[str]
    output_dir: Path
    cwd: Path | None = None
    env: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendAdapter:
    """Complete extension contract for one diagnostic backend family."""

    capability: Capability
    build_command: Callable[[BackendLaunchContext], BackendCommand]
    parse_output: Callable[[Path, ParserContext], list[ResultRecord]]
    budget_parameters: tuple[str, ...]
    budget_defaults: Mapping[str, int]
    eval_budget_cap: int
    hard_ceiling_seconds: int = 7200
    incremental_parse_interval_seconds: float | None = None
    advisory_score_prefix: str = ""
    # Optional score allowlist; execution counters remain in raw records.
    advisory_score_directions: Mapping[str, str] = field(default_factory=dict)

    # Optional plugin metadata with defaults; factories that omit it remain valid.
    target_support: Mapping[str, Any] = field(default_factory=dict)
    evidence_kind: str = "native_diagnostic"
    native_definition: Any = None
    prepare_qualification: Callable | None = None
    qualification_identity: Callable | None = None
    # Native final emission order the parser stamps, as
    # {"source": <final_emission_ordinal_source label>, "coverage": "all_finals" |
    # "finals_with_native_row"}; None = content-hash fallback.
    emission_ordinal: Mapping[str, str] | None = None

    # An exact-length generator consumes a resolved (L, L) through BackendLaunchContext.
    exact_binder_length_range: tuple[int, int] | None = None

    @property
    def family(self) -> str:
        return self.capability.family

    @property
    def budget_formula(self) -> str:
        return " * ".join(self.budget_parameters)

    def estimate_budget(self, config_delta: Mapping[str, object] | None) -> int:
        values = config_delta or {}
        budget = 1
        for name in self.budget_parameters:
            default = int(self.budget_defaults[name])
            raw = values.get(name, default)
            value = int(raw) if isinstance(raw, (int, float)) else default
            budget *= max(1, value)
        return budget


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_backend_adapter(adapter: BackendAdapter) -> None:
    """Fail closed on incomplete or unsafe extension metadata."""

    if not isinstance(adapter, BackendAdapter):
        raise TypeError(f"backend provider returned {type(adapter).__name__}, expected BackendAdapter")
    from .backend_contracts import validate_target_support
    validate_target_support(adapter.target_support)
    if adapter.evidence_kind not in {"native_diagnostic", "independent_evaluation"}:
        raise ValueError("Invalid plugin evidence_kind")
    if adapter.evidence_kind == "independent_evaluation" and adapter.capability.role != "refilter":
        raise ValueError("Independent evaluation requires a parent-bound refilter")
    cap = adapter.capability
    limits = adapter.exact_binder_length_range
    if limits is not None and (cap.role != "generator" or cap.requires_parent_pdb
            or not isinstance(limits, tuple) or len(limits) != 2
            or any(type(n) is not int for n in limits) or not 1 <= limits[0] <= limits[1]):
        raise ValueError("exact_binder_length_range requires a generator and positive integer bounds")
    if any(direction not in {"increase", "decrease"}
           for direction in adapter.advisory_score_directions.values()):
        raise ValueError("advisory score directions must be increase or decrease")
    if not _FAMILY_RE.fullmatch(cap.family):
        raise ValueError(f"invalid backend family name: {cap.family!r}")
    if cap.role not in {"generator", "seq_redesign", "refilter"}:
        raise ValueError(
            f"extension {cap.family} role must be generator, seq_redesign or advisory refilter; "
            "new canonical scorers require a reviewed core integration"
        )
    if cap.role == "refilter" and not cap.requires_parent_pdb:
        raise ValueError("advisory refilter extensions require an explicit parent")
    interval = adapter.incremental_parse_interval_seconds
    if adapter.advisory_score_prefix and not adapter.advisory_score_prefix.startswith(cap.family + "_"):
        raise ValueError("Advisory score prefix must belong to the adapter family")
    if interval is not None:
        import math
        if isinstance(interval, bool) or not math.isfinite(interval) or interval < 10:
            raise ValueError("incremental parse interval must be finite and >= 10 seconds")
    if not cap.outputs_diagnostic_only:
        raise ValueError(
            f"extension {cap.family} must set outputs_diagnostic_only=True; "
            "extension-native scores cannot mint strict/SU credit"
        )
    if cap.availability != "available":
        raise ValueError(f"extension {cap.family} must register as available")
    if not callable(adapter.build_command) or not callable(adapter.parse_output):
        raise ValueError(f"extension {cap.family} needs command and parser callables")
    if not adapter.budget_parameters or len(set(adapter.budget_parameters)) != len(adapter.budget_parameters):
        raise ValueError(f"extension {cap.family} needs unique budget parameters")
    if adapter.eval_budget_cap < 1:
        raise ValueError(f"extension {cap.family} eval_budget_cap must be positive")
    if not 60 <= adapter.hard_ceiling_seconds <= 7 * 24 * 3600:
        raise ValueError(f"extension {cap.family} hard ceiling must be 60s to 7d")
    for name in adapter.budget_parameters:
        if name not in adapter.budget_defaults:
            raise ValueError(f"extension {cap.family} has no default for budget parameter {name}")
        default = adapter.budget_defaults[name]
        if not isinstance(default, int) or isinstance(default, bool) or default < 1:
            raise ValueError(f"extension {cap.family} default {name} must be a positive integer")
        allowed = cap.allowed_params.get(name)
        if not (isinstance(allowed, tuple) and len(allowed) == 2):
            raise ValueError(
                f"extension {cap.family} budget parameter {name} needs a numeric allowed range"
            )
        if not float(allowed[0]) <= default <= float(allowed[1]):
            raise ValueError(f"extension {cap.family} default {name} is outside its allowed range")
    default_budget = adapter.estimate_budget({})
    if default_budget > adapter.eval_budget_cap:
        raise ValueError(
            f"extension {cap.family} default budget {default_budget} exceeds cap "
            f"{adapter.eval_budget_cap}"
        )


def _coerce_provider(value: Any, provider: str) -> BackendAdapter:
    if isinstance(value, BackendAdapter):
        adapter = value
    elif callable(value):
        adapter = value()
    else:
        raise TypeError(f"backend provider {provider} is not an adapter or zero-argument factory")
    validate_backend_adapter(adapter)
    return adapter


def _load_module_provider(spec: str) -> BackendAdapter:
    module_name, separator, attribute = spec.strip().partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError(
            f"invalid TREX_BACKEND_PLUGINS entry {spec!r}; use module:attribute"
        )
    if module_name.split(".")[0].startswith("trex_"):
        from .methods.catalog import import_plugin
        module = import_plugin(module_name)
    else:
        module = importlib.import_module(module_name)
    try:
        value = getattr(module, attribute)
    except AttributeError as exc:
        raise ValueError(f"backend provider not found: {spec}") from exc
    return _coerce_provider(value, spec)


def _entry_points() -> list[Any]:
    if os.environ.get("TREX_DISABLE_ENTRYPOINT_BACKENDS", "0") == "1":
        return []
    points = importlib.metadata.entry_points()
    if hasattr(points, "select"):
        return list(points.select(group=BACKEND_ENTRY_POINT_GROUP))
    return list(points.get(BACKEND_ENTRY_POINT_GROUP, ()))  # pragma: no cover


def load_backend_adapters(*, refresh: bool = False) -> dict[str, BackendAdapter]:
    """Load adapters from entry points and explicit ``module:attribute`` specs."""

    global _CACHE_KEY, _CACHE, _ORIGINS
    explicit = os.environ.get("TREX_BACKEND_PLUGINS", "").strip()
    disabled = os.environ.get("TREX_DISABLE_ENTRYPOINT_BACKENDS", "0").strip()
    key = (explicit, disabled, os.environ.get("TREX_OFFICIAL_BINDER_DEFAULTS", "0"),
           os.environ.get("TREX_BINDCRAFT2_SETTINGS_MODE", "inherit"),
           os.environ.get("TREX_ARCREFINE_PARAMETERS"))
    if not refresh and _CACHE is not None and _CACHE_KEY == key:
        return dict(_CACHE)

    providers: list[tuple[str, Any]] = []
    for point in sorted(_entry_points(), key=lambda item: (item.name, item.value)):
        # Installed metadata must not import an older installed trex_* package
        # while the host runs from a newer source checkout.
        value = (_load_module_provider(point.value)
                 if point.value.split(".")[0].startswith("trex_") else point.load())
        providers.append((f"entrypoint:{point.name}={point.value}", value))
    for spec in (item.strip() for item in explicit.split(",")):
        if spec:
            providers.append((f"env:{spec}", _load_module_provider(spec)))

    adapters: dict[str, BackendAdapter] = {}
    origins: dict[str, str] = {}
    for provider, value in providers:
        adapter = _coerce_provider(value, provider)
        if adapter.family in adapters:
            raise ValueError(f"duplicate backend family {adapter.family!r} from {provider} "
                             f"(already provided by {origins[adapter.family]})")
        adapters[adapter.family] = adapter
        origins[adapter.family] = provider

    _CACHE_KEY = key
    _CACHE = dict(adapters)
    _ORIGINS = origins
    return adapters


def backend_adapter_origins() -> dict[str, str]:
    """Provider origin (``entrypoint:...`` or ``env:...``) of each loaded family."""

    load_backend_adapters()
    return dict(_ORIGINS or {})


def clear_backend_adapter_cache() -> None:
    """Clear loader state (primarily for tests and interactive development)."""

    global _CACHE_KEY, _CACHE, _ORIGINS
    _CACHE_KEY = None
    _CACHE = None
    _ORIGINS = None


def get_backend_adapter(family: str) -> BackendAdapter | None:
    return load_backend_adapters().get(family)


#: seq_redesign adapters whose outputs keep their own diagnostic paths (not design redesign).
_DIAGNOSTIC_REDESIGN_FAMILIES = frozenset({"proton_pottsmpnn_redesign", "arcrefine"})


def is_design_redesign(family: str | None) -> bool:
    """A loaded seq_redesign family whose outputs are new binder designs (e.g. ProteinMPNN)."""
    if not family or family in _DIAGNOSTIC_REDESIGN_FAMILIES:
        return False
    adapter = get_backend_adapter(family)
    return adapter is not None and adapter.capability.role == "seq_redesign"


def validate_backend_command(command: BackendCommand, output_root: Path) -> BackendCommand:
    """Validate an adapter-built direct command before a worker is started."""

    argv = tuple(str(item) for item in command.argv)
    if not argv or any(not item or "\x00" in item for item in argv):
        raise ValueError("backend command argv must contain non-empty strings")
    root = output_root.expanduser().resolve()
    out = command.output_dir.expanduser()
    if not out.is_absolute():
        out = root / out
    out = out.resolve()
    try:
        out.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"backend output_dir must stay under {root}: {out}") from exc
    cwd = command.cwd.expanduser().resolve() if command.cwd is not None else None
    if cwd is not None and not cwd.is_dir():
        raise ValueError(f"backend cwd does not exist: {cwd}")
    env = {str(key): str(value) for key, value in command.env.items()}
    if any(not key or "=" in key or "\x00" in key or "\x00" in value for key, value in env.items()):
        raise ValueError("backend environment contains an invalid name or value")
    return BackendCommand(argv=argv, output_dir=out, cwd=cwd, env=env)


def validate_extension_records(
    adapter: BackendAdapter,
    records: list[ResultRecord],
    context: ParserContext,
) -> list[ResultRecord]:
    """Enforce provenance and diagnostic-only semantics on plugin parser rows."""

    seen: set[str] = set()
    for record in records:
        if not isinstance(record, ResultRecord):
            raise ValueError(f"extension {adapter.family} parser returned a non-ResultRecord")
        if record.method_family != adapter.family:
            raise ValueError(
                f"extension {adapter.family} emitted method_family={record.method_family!r}"
            )
        if record.target_id != context.target_id:
            raise ValueError(
                f"extension {adapter.family} emitted target_id={record.target_id!r}, "
                f"expected {context.target_id!r}"
            )
        if not record.result_id or record.result_id in seen:
            raise ValueError(f"extension {adapter.family} emitted an empty or duplicate result_id")
        seen.add(record.result_id)
        canonical = {"pLDDT", "iPAE", "binder_scRMSD"} & set(record.metrics or {})
        if canonical:
            raise ValueError(
                f"diagnostic extension {adapter.family} emitted canonical strict fields "
                f"{sorted(canonical)}; use backend-prefixed diagnostics and canonical score conversion"
            )
    return records


def backend_extension_provenance() -> list[dict[str, Any]]:
    """Return compact provider/source metadata for ``run_provenance.json``."""

    rows: list[dict[str, Any]] = []
    for family, adapter in sorted(load_backend_adapters().items()):
        callback = adapter.build_command
        while isinstance(callback, partial):
            callback = callback.func
        module = inspect.getmodule(callback)
        source = inspect.getsourcefile(callback)
        source_path = Path(source).resolve() if source else None
        rows.append({
            "family": family,
            "module": module.__name__ if module is not None else None,
            "source_path": str(source_path) if source_path else None,
            "source_sha256": _sha256(source_path) if source_path and source_path.is_file() else None,
            "budget_formula": adapter.budget_formula,
            "budget_defaults": dict(adapter.budget_defaults),
            "eval_budget_cap": adapter.eval_budget_cap,
            "hard_ceiling_seconds": adapter.hard_ceiling_seconds,
            "incremental_parse_interval_seconds": adapter.incremental_parse_interval_seconds,
            "advisory_score_directions": dict(adapter.advisory_score_directions),
            "role": adapter.capability.role,
            "runtime_bucket_id": adapter.capability.runtime_bucket_id,
            "diagnostic_only": True,
            "target_support": dict(adapter.target_support),
            "evidence_kind": adapter.evidence_kind,
            "method_provider": adapter.native_definition.provider if adapter.native_definition else None,
            "plugin_source_sha256": adapter.native_definition.source_hash() if adapter.native_definition else None,
        })
    return rows


__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BackendAdapter",
    "BackendCommand",
    "BackendLaunchContext",
    "backend_adapter_origins",
    "backend_extension_provenance",
    "clear_backend_adapter_cache",
    "get_backend_adapter",
    "is_design_redesign",
    "load_backend_adapters",
    "validate_backend_adapter",
    "validate_backend_command",
    "validate_extension_records",
]
