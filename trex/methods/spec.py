"""Immutable method metadata: one authoritative definition per method.

A MethodSpec is the static contract of one method family. It never stores
absolute runtime paths, GPU numbers, the current run's availability or a
qualification verdict; those are run inputs resolved by ``trex.methods.resolve``.
Launch, parse and subprocess code use the adapters directly. Specs are built by
compatibility factories in ``trex.methods.registry`` that read those definitions
(capability registry, BackendAdapter metadata, native manifests and packaged
method cards).

Every nested value is immutable (``FrozenMap``/tuples/frozen dataclasses) and the
fingerprint is a canonical JSON digest, so it does not depend on dict insertion
order, object identity or process memory addresses.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import json
import math
import re
from typing import Any, Iterator

SPEC_SCHEMA = "trex.method-spec.v1"
ROLES = ("generator", "refilter", "seq_redesign", "observation")
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]{1,63}")

# Method lanes. This is the one definition: MethodSpec.lane,
# the resolver, production activation and the tranche controller all read it.
# An *optional* lane's receipt/plugin/source drift makes only that lane
# ``unavailable`` with a reason; it never blocks core activation, start,
# resume or planning, and its frozen per-run resolution is its binding only.
# A campaign whose only configured (or launched) methods are optional lanes is
# not a campaign. Advisory observation protocols (role=observation, kind other
# than canonical_L) are optional lanes; the canonical L protocol is core.
LANES = ("core", "optional")
OPTIONAL_LANE_FAMILIES = frozenset({"proton_pottsmpnn_redesign"})
LANE_BASIS = {
    "proton_pottsmpnn_redesign": "The configured pH lane follows the campaign execution and "
                                 "qualification policy; an unavailable lane does not block the core campaign",
    "advisory_observation": "Advisory observations follow the configured execution and "
                            "qualification policy; they never extend the canonical L barrier or mint strict/SU",
}


def method_lane(family_id: str) -> str:
    """Lane of a method family (independent of discovery: an unloaded provider keeps its lane)."""
    return "optional" if family_id in OPTIONAL_LANE_FAMILIES else "core"


def observation_lane(kind: str) -> str:
    """Canonical primary L is core; every advisory observation protocol is an optional lane."""
    return "core" if kind == "af2_refold" else "optional"


class MethodSpecError(ValueError):
    """Invalid, unknown, duplicate or colliding method metadata."""


class UnknownMethodError(MethodSpecError):
    pass


class DuplicateMethodError(MethodSpecError):
    pass


class MethodCollisionError(MethodSpecError):
    pass


def canonical_digest(value: Any) -> str:
    """Same serialization as ``trex.identity.digest`` (sorted keys, no NaN)."""
    return hashlib.sha256(json.dumps(thaw(value), sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


class FrozenMap(Mapping):
    """Read-only, hashable, insertion-ordered mapping with deeply frozen values."""

    __slots__ = ("_items", "_index")

    def __init__(self, data: Any = ()):
        pairs = data.items() if isinstance(data, Mapping) else data
        items, index = [], {}
        for key, value in pairs:
            if not isinstance(key, str):
                raise MethodSpecError(f"metadata keys must be strings: {key!r}")
            if key in index:
                raise DuplicateMethodError(f"duplicate metadata key: {key}")
            index[key] = len(items)
            items.append((key, freeze(value)))
        object.__setattr__(self, "_items", tuple(items))
        object.__setattr__(self, "_index", index)

    def __getitem__(self, key: str) -> Any:
        return self._items[self._index[key]][1]

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(frozenset(self._items))  # consistent with order-independent equality

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FrozenMap):
            return dict(self._items) == dict(other._items)
        if isinstance(other, Mapping):
            return dict(self._items) == dict(other)
        return NotImplemented

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("FrozenMap is immutable")

    def __delattr__(self, name: str) -> None:
        raise TypeError("FrozenMap is immutable")

    def __reduce__(self):
        return (FrozenMap, (self._items,))

    def __repr__(self) -> str:
        return f"FrozenMap({dict(self._items)!r})"

    def thaw(self) -> dict:
        return {key: thaw(value) for key, value in self._items}

    def get(self, key: str, default: Any = None) -> Any:
        index = self._index.get(key)
        return default if index is None else self._items[index][1]


def freeze(value: Any) -> Any:
    """Deep-freeze JSON-like metadata; callables and arbitrary objects are rejected."""
    if isinstance(value, FrozenMap) or value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MethodSpecError("non-finite value in method metadata")
        return value
    if isinstance(value, Mapping):
        return FrozenMap(value)
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze(item) for item in value)
    if (is_dataclass(value) and not isinstance(value, type) and type(value).__dataclass_params__.frozen
            and hasattr(value, "to_json")):
        return value  # this module's immutable metadata types only
    raise MethodSpecError(f"unsupported metadata value: {type(value).__name__}")


def thaw(value: Any) -> Any:
    """Deep JSON-compatible copy (fresh mutable containers; insertion order kept)."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [thaw(item) for item in value]
    if isinstance(value, frozenset):
        return sorted(thaw(item) for item in value)
    if hasattr(value, "to_json"):
        return value.to_json()
    return value


def _json_fields(obj: Any) -> dict:
    return {f.name: thaw(getattr(obj, f.name)) for f in fields(obj) if f.compare}


@dataclass(frozen=True)
class ProviderIdentity:
    """Where a definition comes from; source hashes are content, never addresses."""
    kind: str                      # builtin | plugin | observation_protocol
    provider: str                  # factory/provider string
    origin: str                    # builtin | entrypoint:<name>=<value> | env:<module:attr>
    module: str | None = None
    package_root: str | None = None   # repository-relative directory; None outside this checkout
    plugin_package: str | None = None  # plugins/<dir> name for runtime_closure_v2; None for host code
    source_sha256: str | None = None   # digest over relative-path -> file sha256
    native_provider: str | None = None  # NativeMethod provider string, when present
    native_revision: str | None = None  # pinned upstream commit from a native manifest
    manifest_sha256: str | None = None
    legacy_alias: str | None = None     # trex.methods.catalog.LEGACY_PROVIDERS entry satisfied

    def __post_init__(self):
        if self.kind not in {"builtin", "plugin", "observation_protocol"}:
            raise MethodSpecError(f"unknown provider kind: {self.kind}")

    def to_json(self) -> dict:
        return _json_fields(self)


@dataclass(frozen=True)
class ParameterDomain:
    """One parameter domain; ``to_legacy`` returns the registry's tuple/list form."""
    kind: str                       # range | enum
    low: int | float | None = None
    high: int | float | None = None
    values: tuple = ()
    integer: bool = False

    def __post_init__(self):
        if self.kind == "range":
            if self.low is None or self.high is None:
                raise MethodSpecError("range domains need low and high")
        elif self.kind == "enum":
            object.__setattr__(self, "values", freeze(tuple(self.values)))
        else:
            raise MethodSpecError(f"unknown parameter domain kind: {self.kind}")

    @classmethod
    def from_legacy(cls, value: Any, *, integer: bool) -> "ParameterDomain":
        if isinstance(value, tuple) and len(value) == 2:
            return cls("range", low=value[0], high=value[1], integer=integer)
        if isinstance(value, list):
            return cls("enum", values=tuple(value), integer=integer)
        raise MethodSpecError(f"unsupported legacy parameter range: {value!r}")

    def to_legacy(self):
        return (self.low, self.high) if self.kind == "range" else list(self.values)

    def admits(self, value: Any) -> bool:
        """Native-API admissibility; enum choices share declared-type normalization."""
        if self.kind == "enum":
            from .capability import _allowed_category
            return _allowed_category(value, self.values)
        if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value):
            return False
        if self.integer and float(value) != int(value):
            return False
        return self.low <= value <= self.high

    def to_json(self) -> dict:
        if self.kind == "range":
            return {"kind": "range", "low": self.low, "high": self.high, "integer": self.integer}
        return {"kind": "enum", "values": thaw(self.values)}


@dataclass(frozen=True)
class ParameterSchema:
    """The static parameter layers.

    ``native_api`` is the method's own declared validity domain (None when the
    built-in executor validates in code and declares no metadata). ``search_bounds``
    are the registry/Table S8 exploration bounds (``Capability.allowed_params``),
    advisory in the campaign view. ``start_values`` are advisory start
    values (executor/manifest defaults). The run's qualified domain is the third
    layer and lives on the ResolvedMethod (qualification receipt).
    """
    native_api: FrozenMap | None
    native_api_source: str
    search_bounds: FrozenMap
    integer_params: frozenset = frozenset()
    start_values: FrozenMap = FrozenMap()

    def to_json(self) -> dict:
        return {"native_api": thaw(self.native_api), "native_api_source": self.native_api_source,
                "search_bounds": thaw(self.search_bounds), "integer_params": sorted(self.integer_params),
                "start_values": thaw(self.start_values)}


@dataclass(frozen=True)
class BudgetPolicy:
    """Per-launch admission work units (not GPU hours)."""
    formula: str | None
    parameters: tuple
    defaults: FrozenMap
    cap: int
    default_budget: int | None
    unit: str = "work_units_not_gpu_hours"

    def to_json(self) -> dict:
        return _json_fields(self)


@dataclass(frozen=True)
class ResourcePolicy:
    reference_runtime_s: int | None
    hard_ceiling_s: int | float
    hard_ceiling_source: str

    def to_json(self) -> dict:
        return _json_fields(self)


@dataclass(frozen=True)
class ProgressPolicy:
    incremental_parse_interval_s: float | None
    watchdog: str

    def to_json(self) -> dict:
        return _json_fields(self)


@dataclass(frozen=True)
class InputContract:
    requires_parent_pdb: bool
    target_support: FrozenMap | None = None
    length_range: tuple | None = None
    conditioning: str | None = None

    def to_json(self) -> dict:
        return _json_fields(self)


@dataclass(frozen=True)
class OutputContract:
    outputs_diagnostic_only: bool
    evidence_kind: str | None = None
    advisory_score_prefix: str | None = None
    advisory_score_directions: FrozenMap = FrozenMap()
    # Static native output bound; None means "bound comes from the run's
    # qualification receipt (output_bound_semantics)", never "unbounded".
    max_finals: int | None = None
    # ``native_final_emission_order_v1``: True when the parser writes a native
    # ``final_emission_ordinal``; ``emission_ordinal_source`` is the honest native order
    # label (the parser's ``final_emission_ordinal_source`` when it stamps one) and
    # ``emission_ordinal_coverage`` is ``all_finals`` or ``finals_with_native_row``
    # (finals without that native row keep the tranche content-hash fallback order).
    emission_ordinal_supported: bool | None = None
    emission_ordinal_source: str | None = None
    emission_ordinal_coverage: str | None = None

    def to_json(self) -> dict:
        return _json_fields(self)


@dataclass(frozen=True)
class EvaluationContract:
    """Observation protocol identity (role=observation entries).

    ``evaluator_family`` is the method family whose evaluator the
    protocol runs (it must be in the campaign allowlist). Advisory
    protocols also name their worker adapter (``execution_family``; None =
    controller-side receipt read), the campaign canonical profile they are
    restricted to (``campaign_observation_profile``; None = any campaign whose
    qualification receipt binds it) and the frozen spec digest.
    """
    kind: str
    observation_profile: str
    evaluator_family: str
    af2_protocol_id: str | None
    seed: int | None
    rmsd_definition: str | None
    input_forms: tuple
    evaluation_key_source: str
    execution_family: str | None = None
    campaign_observation_profile: str | None = None
    protocol_spec_sha256: str | None = None

    def to_json(self) -> dict:
        return _json_fields(self)


@dataclass(frozen=True)
class MethodCard:
    """compact_method_cards_v2 card; the original bytes and key order are kept."""
    family: str
    body: FrozenMap

    @property
    def card_sha256(self) -> str | None:
        return self.body.get("card_sha256")

    def computed_sha256(self) -> str:
        body = {k: thaw(v) for k, v in self.body.items() if k != "card_sha256"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False).encode()).hexdigest()

    def verify(self) -> None:
        if self.computed_sha256() != self.card_sha256:
            raise ValueError("Method card differs from its frozen hash")

    def as_dict(self) -> dict:
        return self.body.thaw()

    def to_json(self) -> dict:
        return {"family": self.family, "card_sha256": self.card_sha256}


@dataclass(frozen=True)
class CapabilityDefaults:
    operator_id: str
    lane_id: str
    cost_class: str | None
    runtime_bucket_id: str | None
    availability: str
    notes: str
    preflight_declared: bool

    def to_json(self) -> dict:
        return _json_fields(self)


@dataclass(frozen=True)
class MethodSpec:
    family_id: str
    role: str
    method_group: str
    variant: str | None
    provider: ProviderIdentity
    inputs: InputContract
    capability: CapabilityDefaults | None = None
    parameters: ParameterSchema | None = None
    budget: BudgetPolicy | None = None
    resources: ResourcePolicy | None = None
    progress: ProgressPolicy | None = None
    outputs: OutputContract | None = None
    evaluation: EvaluationContract | None = None
    card: MethodCard | None = None
    # core | optional; derived from the lane policy above when omitted,
    # and a builder that states another lane is an error (one definition).
    lane: str | None = None
    spec_version: str = "m1"
    schema_version: str = SPEC_SCHEMA
    # Compatibility view only: the ``Capability`` object consumed by the
    # execution path. Excluded from equality, hashing and fingerprint.
    legacy_capability: Any = field(default=None, compare=False, repr=False, hash=False)

    def __post_init__(self):
        if not isinstance(self.family_id, str) or not _ID.fullmatch(self.family_id):
            raise MethodSpecError(f"invalid method id: {self.family_id!r}")
        if self.role not in ROLES:
            raise MethodSpecError(f"{self.family_id}: role must be one of {ROLES}")
        if self.role == "observation":
            if self.evaluation is None or self.capability is not None:
                raise MethodSpecError(f"{self.family_id}: observation entries carry only an evaluation contract")
        elif None in (self.capability, self.parameters, self.budget, self.resources, self.progress, self.outputs):
            raise MethodSpecError(f"{self.family_id}: incomplete method contract")
        if self.card is not None and self.card.family != self.family_id:
            raise MethodSpecError(f"{self.family_id}: card belongs to {self.card.family}")
        lane = (observation_lane(self.evaluation.kind) if self.role == "observation"
                else method_lane(self.family_id))
        if self.lane is None:
            object.__setattr__(self, "lane", lane)
        elif self.lane != lane:
            raise MethodSpecError(f"{self.family_id}: lane {self.lane!r} differs from the lane policy ({lane})")

    def to_json(self) -> dict:
        return _json_fields(self)

    @property
    def fingerprint(self) -> str:
        return canonical_digest(self.to_json())

    def capability_view(self):
        """The ``Capability`` object (compatibility layer; never for observations)."""
        if self.legacy_capability is None:
            raise MethodSpecError(f"{self.family_id} has no capability view")
        return self.legacy_capability


__all__ = [
    "BudgetPolicy", "CapabilityDefaults", "DuplicateMethodError", "EvaluationContract", "FrozenMap",
    "InputContract", "LANES", "LANE_BASIS", "MethodCard", "MethodCollisionError", "MethodSpec", "MethodSpecError",
    "OPTIONAL_LANE_FAMILIES", "OutputContract", "ParameterDomain", "ParameterSchema", "ProgressPolicy",
    "ProviderIdentity", "ROLES", "ResourcePolicy", "SPEC_SCHEMA", "UnknownMethodError", "canonical_digest",
    "freeze", "method_lane", "observation_lane", "thaw",
]
