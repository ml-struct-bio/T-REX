"""Single method resolver.

Order: spec defaults -> validated campaign overrides -> runtime binding and
qualification receipts -> frozen ``resolved_methods.json``. Every campaign
consumer (per-tick capability snapshot, method cards, prompt parameter schema,
L reservation/native output bound, production ``enabled_families``, effective
timeout display) reads the resulting ``ResolvedMethod`` objects.

States are distinct and never inferred from one another:

* ``enabled``     explicitly configured (or required evaluator closure) and discovered;
* ``unavailable`` explicitly configured but no provider is discovered in this process;
* ``disabled``    explicitly listed in ``campaign.disabled_methods`` with a reason;
* ``omitted``     discovered but not mentioned by the campaign (never executable).

Every method and observation protocol has a lane (``MethodSpec.lane``):
``core`` or ``optional``. Optional lanes (the Proton pH lane,
advisory observation protocols) are resolved at lane level: their receipts and
providers are evaluated per tick by the lane and only make the lane unavailable;
their frozen per-run record is their binding. Production needs at least one
configured and launched core method.

Profiles with a static allowlist (``CAMPAIGN_ALLOWLISTS``, e.g. target_frame_campaign) keep
that lane-level isolation and the ``unavailable`` state. The structural profile is
fail-closed instead: its allowlist is the discovered MethodSpec set
(``CampaignMethods.allowlist``), so a configured method whose provider is not
discovered, including an optional Proton lane, raises ``MethodAllowlistError``, and
the discovered set is part of the frozen resolution, so a changed discovery set
(an added or removed plugin) fails a resume.

Conflicts are errors, never last-wins: configured and disabled at once, a family
outside the campaign profile allowlist, production
``enabled_families`` that differ from the resolved set, a disabled evaluator closure,
a plugin outside the reviewed ``runtime_closure_v2`` plugin list, a qualified domain
wider than the method's declared native API, or a changed frozen resolution.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .spec import (DuplicateMethodError, FrozenMap, MethodSpec, MethodSpecError,
                   UnknownMethodError, canonical_digest, freeze, method_lane, observation_lane, thaw)

RESOLVED_SCHEMA = "trex.resolved-methods.v1"
RESOLVED_METHODS_FILE = "resolved_methods.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
STATES = ("enabled", "unavailable", "disabled", "omitted")
_CAPABILITY_KEYS = frozenset({"qualification_receipt", "qualification_sha256"})
_RECEIPT_FIELDS = ("status", "scope", "native_parameters", "output_bound_semantics", "control_support")

# Campaign-profile method allowlists. Policy data, one place; adding a
# method to a campaign is an explicit edit here plus a qualification
# receipt, never a side effect of installing a plugin.
CAMPAIGN_ALLOWLISTS = {
    # Complexa 4 variants, BindCraft2, RFD3->MPNN,
    # PXDesign, ProteinMPNN redesign, Proton-PottsMPNN redesign, ESMFold2 design
    # (receipt-gated), ESMFold2 full (R evaluator) and the canonical AF2 verifier.
    # guideflip, protenix_v2 and esmfold2_fast are not listed.
    "target_frame_campaign": frozenset({
        "complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts",
        "bindcraft2", "rfdiffusion3", "pxdesign", "proteinmpnn_redesign",
        "proton_pottsmpnn_redesign", "esmfold2_design", "esmfold2_full", "structure_refilter"}),
}
ALLOWLIST_BASIS = {
    "structural_campaign": "Registered MethodSpecs; explicit campaign selection and the configured execution/qualification policy apply",
    "target_frame_campaign": "Fixed target-frame campaign method table",
}


class MethodAllowlistError(MethodSpecError):
    pass


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ReceiptBinding:
    path: str
    sha256: str

    def to_json(self) -> dict:
        return {"qualification_receipt": self.path, "qualification_sha256": self.sha256}


@dataclass(frozen=True)
class QualificationRecord:
    """Receipt-derived run layer: status, qualified domain, output bound, controls."""
    receipt: ReceiptBinding | None
    status: Any
    scope: Any
    qualified_domain: Any       # receipt native_parameters (prompt parameter schema)
    output_bound: Any           # receipt output_bound_semantics
    control_support: Any        # stop/checkpoint/resume support
    allowed_status: bool

    def to_json(self) -> dict:
        return {"receipt": self.receipt.to_json() if self.receipt else None, "status": thaw(self.status), "scope": thaw(self.scope),
                "native_parameters": thaw(self.qualified_domain),
                "output_bound_semantics": thaw(self.output_bound),
                "control_support": thaw(self.control_support), "allowed_status": self.allowed_status}


@dataclass(frozen=True)
class ReceiptVerifier:
    """Qualification-receipt checks for one configured method."""
    target_profile_sha256: str
    evaluator_profile_sha256: str
    mode: str
    repo_root: Path = REPO_ROOT
    reuse_target_qualification: bool = False

    def __call__(self, family: str, entry: Mapping) -> QualificationRecord:
        receipt_path = Path(entry["qualification_receipt"])
        if _file_sha256(receipt_path) != entry["qualification_sha256"]:
            raise ValueError("Method qualification changed")
        receipt = json.loads(receipt_path.read_text())
        from ..execution.acceptance_scope import target_qualification_matches
        if (receipt.get("schema") != "trex.method-qualification.v1"
                or receipt.get("method_family") != family
                or not target_qualification_matches(receipt.get("target_profile_sha256"), self.target_profile_sha256,
                        reuse=self.reuse_target_qualification and method_lane(family) == "core")
                or receipt.get("evaluator_profile_sha256") != self.evaluator_profile_sha256):
            raise ValueError("Qualification scope/profile mismatch")
        allowed_status = receipt.get("status") == "qualified" or (
            receipt.get("status") == "qualification_only" and self.mode == "adaptive_qualification")
        for path, sha in receipt.get("runtime_files", {}).items():
            if _file_sha256(Path(path)) != sha:
                raise ValueError("Native runtime differs from qualification")
        from ..qualification import receipts as _receipts
        if _receipts.has_closure(receipt):
            _receipts.verify_closure(receipt, sources_key="native_sources", repo_root=self.repo_root)
        for path, sha in receipt.get("native_sources", {}).items():
            relative = Path(path)
            if (relative.is_absolute() or ".." in relative.parts or not relative.parts
                    or relative.parts[0] not in {"trex", "plugins"}):
                raise ValueError("Invalid native source qualification path")
            if _file_sha256(self.repo_root / relative) != sha:
                raise ValueError("Native adapter source differs from qualification")
        missing = [name for name in _RECEIPT_FIELDS if name not in receipt]
        if missing:
            raise ValueError("Qualification receipt lacks required fields: " + ", ".join(missing))
        return QualificationRecord(
            receipt=ReceiptBinding(str(entry["qualification_receipt"]), entry["qualification_sha256"]),
            status=freeze(receipt["status"]), scope=freeze(receipt["scope"]),
            qualified_domain=freeze(receipt["native_parameters"]),
            output_bound=freeze(receipt["output_bound_semantics"]),
            control_support=freeze(receipt["control_support"]), allowed_status=allowed_status)


@dataclass(frozen=True)
class CampaignMethods:
    """Validated campaign overrides from the v1 tranche config (+ production activation)."""
    goal_profile: str
    mode: str | None
    configured: FrozenMap          # family -> raw capability entry, config order
    disabled: FrozenMap            # family -> reason
    enabled_families: tuple | None  # production launch list; None outside production
    runtime_source_profile: str | None
    runtime_plugin_packages: tuple | None
    observation_protocols: FrozenMap
    require_qualification: bool = True
    # Lanes are not a campaign choice: optional lanes come from the lane
    # policy in trex.methods.spec (MethodSpec.lane), never from this object.

    @property
    def allowlist(self) -> frozenset | None:
        from ..campaign_profiles import STRUCTURAL_GOAL_PROFILE
        if self.goal_profile == STRUCTURAL_GOAL_PROFILE:
            from .registry import MethodRegistry
            return frozenset(MethodRegistry.discover().specs)
        return CAMPAIGN_ALLOWLISTS.get(self.goal_profile)

    @classmethod
    def from_tranche_config(cls, config: Mapping, *, activation: Mapping | None = None,
                            goal_profile: str | None = None) -> "CampaignMethods":
        if goal_profile is None:
            from ..campaign_profiles import goal_profile as current
            goal_profile = current()
        campaign = config.get("campaign") or {}
        if not isinstance(campaign, Mapping):
            raise ValueError("campaign config must be an object")
        capabilities = campaign.get("capabilities", {})
        disabled = campaign.get("disabled_methods", {})
        if not isinstance(capabilities, Mapping) or not isinstance(disabled, Mapping):
            raise ValueError("campaign.capabilities and campaign.disabled_methods must be objects")
        from ..qualification.policy import required
        certified = required(config)
        for family, entry in capabilities.items():
            if not certified:
                from ..qualification.policy import execution_contract
                if not isinstance(entry, Mapping) or set(entry) != {"execution_contract"}:
                    raise ValueError(f"{family}: development execution needs an explicit execution_contract")
                execution_contract(entry["execution_contract"])
                continue
            if method_lane(family) == "optional":
                continue  # lane-level receipt problems become typed lane unavailability
            if (not isinstance(entry, Mapping) or set(entry) != _CAPABILITY_KEYS
                    or not all(isinstance(entry[k], str) and entry[k] for k in _CAPABILITY_KEYS)):
                raise ValueError(f"Invalid method capability override for {family}: "
                                 "exactly qualification_receipt and qualification_sha256 are required")
        for family, reason in disabled.items():
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"Disabled method {family} needs an explicit reason")
        enabled, packages, source_profile = None, None, None
        if activation is not None:
            launch = activation.get("launch") or {}
            enabled = launch.get("enabled_families")
            if not isinstance(enabled, list) or not all(isinstance(f, str) and f for f in enabled):
                raise ValueError("Explicit production model and family selection required")
            enabled = tuple(enabled)
            source_profile = activation.get("runtime_source_profile", "all_sources_v1")
            raw = activation.get("runtime_plugin_packages")
            packages = tuple(raw) if isinstance(raw, list) else None
        protocols = campaign.get("observation_protocols", {})
        if not isinstance(protocols, Mapping):
            raise ValueError("campaign.observation_protocols must be an object")
        return cls(goal_profile=goal_profile, mode=config.get("mode"),
                   configured=FrozenMap((f, freeze(e)) for f, e in capabilities.items()),
                   disabled=FrozenMap(disabled), enabled_families=enabled,
                   runtime_source_profile=source_profile, runtime_plugin_packages=packages,
                   observation_protocols=FrozenMap(protocols), require_qualification=certified)


def effective_timeout(family: str, spec: MethodSpec | None) -> dict:
    """Effective worker ceiling with its origin; same precedence as the controller."""
    from ..campaign.runtime import timeouts
    default = (spec.resources.hard_ceiling_s if spec is not None and spec.resources is not None
               else timeouts.DEFAULT_HARD_CEILING_S)
    source = (spec.resources.hard_ceiling_source if spec is not None and spec.resources is not None
              else "default:DEFAULT_HARD_CEILING_S(provider_not_loaded)")
    from ..tasks.control import active_control, enabled
    if enabled():
        return {"effective_s": float(active_control().action_caps_s.get(family, 30)), "default_s": default,
                "origin": "task_control:action_caps_s"}
    configured = json.loads(os.environ.get("TREX_WORKER_TIMEOUT_S", "{}"))
    if family in configured:
        from ..campaign.execution_policy import validate_worker_timeouts
        validate_worker_timeouts(configured)
        value = configured[family]
        return {"effective_s": float(value), "default_s": default,
                "origin": "campaign_override:TREX_WORKER_TIMEOUT_S"}
    return {"effective_s": float(default), "default_s": default, "origin": source}


def _check_qualified_domain(family: str, spec: MethodSpec, domain: Any) -> str:
    """The qualified domain may narrow, never widen, a declared native API (no clipping)."""
    if not isinstance(domain, Mapping):
        raise ValueError(f"{family}: qualified native_parameters must be an object")
    native = spec.parameters.native_api
    if native is None:
        return "native_api_undeclared"
    for name, rule in domain.items():
        api = native.get(name)
        if api is None or not isinstance(rule, Mapping):
            raise ValueError(f"{family}: qualified parameter {name} is not a declared native API parameter")
        if "enum" in rule:
            if not isinstance(rule["enum"], (list, tuple)) or not all(api.admits(v) for v in rule["enum"]):
                raise ValueError(f"{family}: qualified domain exceeds native API validity: {name}")
            continue
        low = rule.get("minimum", rule.get("exclusiveMinimum"))
        high = rule.get("maximum")
        if (api.kind != "range" or low is None or high is None
                or any(isinstance(v, bool) or type(v) not in (int, float) or not math.isfinite(v)
                       for v in (low, high))
                or low < api.low or high > api.high
                or (api.integer and rule.get("type") != "integer")):
            raise ValueError(f"{family}: qualified domain exceeds native API validity: {name}")
    return "qualified_domain_within_native_api"


def initial_l_quota(output_bound: Mapping, config_delta: Mapping, *, tranche_size=None, family=None) -> int:
    """The one initial primary-L reservation rule.

    Supervisor headroom and admission use the same qualified output bound.
    PXDesign can return at most one ranked row per raw sample drawn.
    """
    from ..execution.tranches import TRANCHE_SIZE, _count
    size = TRANCHE_SIZE if tranche_size is None else _count(tranche_size)
    if output_bound.get("kind") == "qualified_exact_parameter_bound":
        count = config_delta.get(output_bound["parameter"], output_bound["default"])
        if type(count) is not int or count < 1:
            raise ValueError("Native output count must be a positive integer")
        if family == "pxdesign" and "num_samples" in config_delta:
            samples = config_delta["num_samples"]
            if type(samples) is not int or samples < 1:
                raise ValueError("PXDesign raw sample count must be a positive integer")
            count = min(count, samples)
        return min(size, count)
    return size


def _output_bound(family: str, bound: Any) -> dict:
    """Validate the receipt's native output bound and state the initial L reservation rule."""
    from ..execution.tranches import TRANCHE_SIZE, _count
    if not isinstance(bound, Mapping):
        raise ValueError(f"{family}: output_bound_semantics must be an object")
    kind = bound.get("kind")
    if kind == "qualified_exact_parameter_bound":
        parameter = bound.get("parameter")
        if not isinstance(parameter, str) or not parameter:
            raise ValueError(f"{family}: exact output bound needs its count parameter")
        try:
            if type(bound.get("default")) is not int or bound["default"] < 1:
                raise ValueError("Native output count must be a positive integer")
        except ValueError as exc:
            raise ValueError(f"{family}: exact output bound default: {exc}") from None
        rule = f"min(campaign evaluation_tranche_size, explicit {parameter} or its native default {bound['default']})"
        if family == "pxdesign":
            rule += ", capped by the number of raw samples drawn"
    elif kind == "bounded_initial_tranche":
        limit = bound.get("initial_unique_limit")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= TRANCHE_SIZE:
            raise ValueError(f"{family}: bounded initial tranche limit must be an integer in 1..{TRANCHE_SIZE}")
        rule = f"campaign evaluation_tranche_size unique sequences (historical declared limit {limit})"
    else:
        rule = "campaign evaluation_tranche_size unique sequences"
    return {"semantics": thaw(bound), "initial_L_quota_rule": rule}


@dataclass(frozen=True)
class ResolvedMethod:
    family: str
    state: str
    origin: tuple = ()
    reasons: tuple = ()
    spec: MethodSpec | None = None
    binding: Any = None                 # ReceiptBinding, or the raw lane-level entry
    qualification: QualificationRecord | None = None
    executable: bool | None = None      # per tick; never frozen
    effective: FrozenMap = FrozenMap()
    lane: str = "core"                  # MethodSpec.lane, or the lane policy for an undiscovered family
    # Typed per-tick receipt/runtime/source drift of a configured core method
    # (also listed in ``reasons``); never frozen. The family is non-executable while it lasts.
    drift: tuple = ()

    def __post_init__(self):
        if self.state not in STATES:
            raise MethodSpecError(f"unknown resolved state: {self.state}")
        if self.lane != (self.spec.lane if self.spec is not None else method_lane(self.family)):
            raise MethodSpecError(f"{self.family}: resolved lane differs from its MethodSpec lane")

    @property
    def lane_level(self) -> bool:
        """An optional lane's receipt/plugin is evaluated per tick by the lane."""
        return self.lane == "optional"

    def binding_config(self) -> dict:
        return self.binding.to_json() if isinstance(self.binding, ReceiptBinding) else thaw(self.binding)

    def snapshot_entry(self) -> dict:
        """Per-tick capability snapshot entry."""
        if self.qualification is None and self.drift:
            # A drifted core method is a typed non-executable capability (same keys).
            cap = self.spec.capability if self.spec is not None else None
            return {"qualification_status": None, "executable": False,
                    "qualification_sha256": getattr(self.binding, "sha256", None),
                    "scope": None, "native_parameters": {}, "output_bound_semantics": {}, "control_support": None,
                    "requires_parent_pdb": bool(self.spec is not None and self.spec.inputs.requires_parent_pdb),
                    "operator_id": cap.operator_id if cap else None, "lane_id": cap.lane_id if cap else None,
                    "resource_class": cap.cost_class if cap else None,
                    "runtime_bucket_id": cap.runtime_bucket_id if cap else None}
        if self.qualification is None:
            raise MethodSpecError(f"{self.family} has no verified qualification receipt")
        spec, q = self.spec, self.qualification
        cap = spec.capability if spec is not None else None
        return {"qualification_status": thaw(q.status), "executable": bool(self.executable),
                "qualification_sha256": q.receipt.sha256 if q.receipt else None,
                "scope": thaw(q.scope), "native_parameters": thaw(q.qualified_domain),
                "output_bound_semantics": thaw(q.output_bound),
                "control_support": thaw(q.control_support),
                "requires_parent_pdb": bool(spec is not None and spec.inputs.requires_parent_pdb),
                "operator_id": cap.operator_id if cap else None,
                "lane_id": cap.lane_id if cap else None,
                "resource_class": cap.cost_class if cap else None,
                "runtime_bucket_id": cap.runtime_bucket_id if cap else None}

    def to_json(self) -> dict:
        return self.document()

    def document(self) -> dict:
        """Frozen (per-run) description; per-tick executability is excluded.

        A lane-level family freezes only its configured binding: its plugin
        presence, source and receipt are evaluated per tick and may make the lane
        unavailable, never the controller fail. That holds for static-allowlist
        profiles; in the structural profile a configured provider that is not
        discovered (Proton included) is already a ``MethodAllowlistError`` at
        resolution (fail-closed; see the module docstring). A disabled family freezes
        its reason.
        """
        if self.lane_level and self.state != "disabled":
            body = {"origin": list(self.origin), "binding": thaw(self.binding), "lane_level": True,
                    "lane": self.lane}
            return {**body, "fingerprint": canonical_digest(body)}
        if self.state == "disabled":
            body = {"state": self.state, "origin": list(self.origin), "reasons": list(self.reasons)}
            return {**body, "fingerprint": canonical_digest(body)}
        body = {"state": self.state, "origin": list(self.origin),
                "reasons": [r for r in self.reasons if r not in self.drift],  # drift is per tick
                "spec": self.spec.to_json() if self.spec is not None else None,
                "spec_fingerprint": self.spec.fingerprint if self.spec is not None else None,
                "binding": self.binding_config() if self.binding is not None else None,
                "qualification": (self.qualification.to_json() if self.qualification is not None else None),
                "effective": thaw(self.effective)}
        return {**body, "fingerprint": canonical_digest(body)}


@dataclass(frozen=True)
class ResolvedMethodSet:
    goal_profile: str
    mode: str | None
    allowlist: frozenset | None
    methods: FrozenMap               # configured (config order), closure, disabled, omitted
    observations: FrozenMap
    registry: Any = field(default=None, compare=False, repr=False, hash=False)

    def configured(self) -> list:
        return [(f, m) for f, m in self.methods.items() if "campaign.capabilities" in m.origin]

    def enabled_families(self) -> list:
        """Families the campaign explicitly enables (configured or evaluator closure),
        whether or not this process can run them (``unavailable`` stays visible)."""
        return sorted(f for f, m in self.methods.items()
                      if {"campaign.capabilities", "evaluator_closure"} & set(m.origin))

    def core_methods(self) -> list:
        """Configured core-lane methods: the campaign itself."""
        return [(f, m) for f, m in self.configured() if m.lane == "core"]

    def optional_lanes(self) -> list:
        """Configured optional-lane methods: unavailable on drift, never fatal."""
        return [(f, m) for f, m in self.configured() if m.lane == "optional"]

    def capability_registry(self):
        return self.registry.capability_registry()

    def document(self) -> dict:
        """The per-run frozen resolution: campaign-selected methods plus the allowlist.

        Omitted (discovered, unconfigured) methods and raw discovery environment are
        excluded from ``methods``, so an equivalent environment spelling does not fail
        a resume. The ``allowlist`` families are frozen too: for a static-allowlist
        profile they are the fixed table, but for the structural profile they are the
        discovered set, so installing or removing any plugin fails a resume there
        (fail-closed; see the module docstring).
        """
        return {"schema": RESOLVED_SCHEMA, "goal_profile": self.goal_profile, "mode": self.mode,
                "allowlist": {"profile": self.goal_profile,
                              "families": sorted(self.allowlist) if self.allowlist is not None else None,
                              "basis": ALLOWLIST_BASIS.get(self.goal_profile)},
                "methods": {f: m.document() for f, m in self.methods.items() if m.state != "omitted"},
                "observation_protocols": {pid: _observation_document(entry)
                                          for pid, entry in self.observations.items()}}

    def omitted(self) -> list:
        return sorted(f for f, m in self.methods.items() if m.state == "omitted")

    def drifted(self) -> dict:
        """Configured methods whose receipt/runtime/source drifted this tick -> typed reasons."""
        return {f: list(m.drift) for f, m in self.methods.items() if m.drift}

    def freeze(self, path: Path) -> dict:
        """Write once per run; a different resolution on resume is an error (no hot reload).

        A method that drifted this tick (non-executable, re-verified every tick) is
        compared as its frozen record, so one family's drift never fails the others; the
        first write of a run refuses any drift (a fresh start stays strict).
        """
        from ..identity import atomic_json, exclusive_lock
        document = self.document()
        drifted = self.drifted()
        path = Path(path)
        with exclusive_lock(path.with_name(path.name + ".lock")):
            if path.exists():
                frozen, current = json.loads(path.read_text()), json.loads(json.dumps(document))
                for family in drifted:
                    if family in frozen.get("methods", {}):
                        current["methods"][family] = frozen["methods"][family]
                if frozen != current:
                    changed = sorted(k for k in set(frozen) | set(current) if frozen.get(k) != current.get(k))
                    methods = sorted(f for f in set(frozen.get("methods", {})) | set(current["methods"])
                                     if frozen.get("methods", {}).get(f) != current["methods"].get(f))
                    raise ValueError("Resolved methods changed within this run; method, plugin, receipt "
                                     f"or override changes apply only to a new run (fields={changed}, "
                                     f"methods={methods})")
            elif drifted:
                family, reasons = next(iter(sorted(drifted.items())))
                raise ValueError(f"{family}: {reasons[0]}")
            else:
                atomic_json(path, document)
        return document


def _observation_document(entry) -> dict:
    """Frozen record of one configured observation protocol.

    Core (canonical L) protocols freeze their registration and spec fingerprint.
    Optional (advisory) protocols are lane-level like the Proton lane: only their
    binding is frozen; registration, spec drift and receipts are evaluated per
    tick and make only that protocol unavailable.
    """
    entry = thaw(entry)
    if entry.get("lane") == "optional":
        return {"kind": entry["kind"], "configured": entry["configured"], "lane": "optional", "lane_level": True}
    return {k: entry[k] for k in ("kind", "configured", "state", "spec_fingerprint", "lane")}


def resolve_observations(observations: Mapping, campaign: CampaignMethods) -> FrozenMap:
    """Resolve configured observation protocols against the registered observation specs.

    ``observations`` is the registry's protocol -> MethodSpec(role=observation) map
    (``MethodRegistry.observations`` or the discovery-free
    ``registry.observation_specs()``). A registered protocol whose configured kind
    differs from its spec is an error; a registered advisory protocol whose
    evaluator family is outside the campaign allowlist is a ``MethodAllowlistError``. Unregistered
    IDs are recorded (``unregistered_protocol``) and never executable. A declared
    campaign scope (e.g. a mouse protocol bound to one canonical observation profile) is recorded; a mismatch makes the
    protocol unavailable at runtime, it does not fail the core campaign.
    """
    from ..campaign_profiles import GOAL_PROFILES, observation_for_goal
    allowlist = campaign.allowlist
    canonical = observation_for_goal(campaign.goal_profile) if campaign.goal_profile in GOAL_PROFILES else None
    out = {}
    for protocol_id, protocol in campaign.observation_protocols.items():
        spec = observations.get(protocol_id)
        kind = protocol.get("kind") if isinstance(protocol, Mapping) else None
        if spec is not None and kind != spec.evaluation.kind:
            raise ValueError(f"Observation protocol {protocol_id} kind {kind!r} differs from its registered "
                             f"{spec.evaluation.kind!r} spec")
        lane = spec.lane if spec is not None else observation_lane(kind)
        scope = None
        if spec is not None and lane == "optional":
            family = spec.evaluation.evaluator_family
            from ..campaign_profiles import STRUCTURAL_GOAL_PROFILE
            # Common campaigns discover executable adapters. First-party
            # observations have no same-named generator to discover.
            executable = (spec.evaluation.execution_family
                          if campaign.goal_profile == STRUCTURAL_GOAL_PROFILE else None) or family
            if allowlist is not None and executable not in allowlist:
                raise MethodAllowlistError(
                    f"Observation protocol {protocol_id} runs {executable}, outside the {campaign.goal_profile} "
                    f"allowlist ({ALLOWLIST_BASIS[campaign.goal_profile]})")
            wanted = spec.evaluation.campaign_observation_profile
            from ..campaign_profiles import observation_scope_matches
            scope = ("any_bound_campaign" if wanted is None else "matches" if observation_scope_matches(wanted, canonical)
                     else f"campaign_observation_profile_is_not_{wanted}")
        out[protocol_id] = {"kind": kind, "configured": thaw(protocol),
                            "state": "registered" if spec is not None else "unregistered_protocol",
                            "lane": lane, "spec_fingerprint": spec.fingerprint if spec is not None else None,
                            "evaluator_family": spec.evaluation.evaluator_family if spec is not None else None,
                            "campaign_scope": scope}
    return FrozenMap(out)


def _check_runtime_closure(family: str, spec: MethodSpec, campaign: CampaignMethods) -> None:
    """Production plugins must run from reviewed runtime code (``runtime_closure_v2``).

    Accepted locations: ``plugins/<pkg>/...`` (``pkg`` in ``runtime_plugin_packages``
    when that list is given) or host ``trex/...``; never test/doc/benchmark trees,
    other checkout directories or code outside the checkout.
    """
    from ..execution.production import NONRUNTIME_DIRS
    root = spec.provider.package_root
    if root is None:
        raise ValueError(f"Enabled plugin method {family} is outside the reviewed checkout")
    parts = Path(root).parts
    if NONRUNTIME_DIRS.intersection(parts) or not (
            (len(parts) > 1 and parts[0] == "plugins") or parts[0] == "trex"):
        raise ValueError(f"Enabled plugin method {family} is outside the reviewed runtime closure: {root}")
    packages = campaign.runtime_plugin_packages
    if (parts[0] == "plugins" and campaign.runtime_source_profile == "runtime_closure_v2"
            and packages is not None and parts[1] not in packages):
        raise ValueError("Capability uses a plugin outside the reviewed runtime closure")


def _evaluator_closure(registry, goal_profile: str) -> str | None:
    from ..campaign_profiles import GOAL_PROFILES, observation_for_goal
    if goal_profile not in GOAL_PROFILES:
        return None
    observation = registry.observations.get(observation_for_goal(goal_profile))
    return observation.evaluation.evaluator_family if observation is not None else None


def _drift_kind(exc: BaseException, entry: Mapping) -> str:
    message = str(exc)
    if "Native runtime differs" in message:
        return "runtime_drift"
    if "Native adapter source differs" in message:
        return "source_drift"
    if "Method qualification changed" in message or (
            isinstance(exc, OSError) and str(getattr(exc, "filename", "")) == str(entry.get("qualification_receipt"))):
        return "receipt_drift"
    return "qualification_invalid"


def resolve(registry, campaign: CampaignMethods, *, verifier=None, isolate_drift: bool = False) -> ResolvedMethodSet:
    """Resolve every discovered/configured method; ``verifier`` adds receipt verification.

    ``isolate_drift`` (per-tick campaign resolution): a configured core
    method whose receipt verification fails becomes non-executable with a typed drift reason
    instead of failing every family; it is re-verified on the next resolution.
    """
    configured, disabled, allowlist = campaign.configured, campaign.disabled, campaign.allowlist
    both = sorted(set(configured) & set(disabled))
    if both:
        raise ValueError(f"Methods both configured and disabled: {both}")
    if allowlist is not None:
        outside = [f for f in configured if f not in allowlist]
        if outside:
            raise MethodAllowlistError(f"Methods outside the {campaign.goal_profile} allowlist "
                                       f"({ALLOWLIST_BASIS[campaign.goal_profile]}): {outside}")
    for family in disabled:
        if not registry.known(family) and not (allowlist and family in allowlist):
            raise UnknownMethodError(f"unknown method family {family!r} in disabled_methods")
    evaluator = _evaluator_closure(registry, campaign.goal_profile) if configured else None
    enabled = campaign.enabled_families
    if enabled is not None:
        if len(set(enabled)) != len(enabled):
            raise DuplicateMethodError("Production enabled_families contains duplicates")
        if allowlist is not None:
            outside = sorted(f for f in enabled if f not in allowlist)
            if outside:
                raise MethodAllowlistError(f"Production enabled_families outside the {campaign.goal_profile} "
                                           f"allowlist: {outside}")
        # Optional lanes never activate or launch a campaign alone.
        core = {f for f in configured if method_lane(f) == "core"}
        if not core:
            raise ValueError("No production core method capability; an optional lane alone cannot activate "
                             "production")
        if not core & set(enabled):
            raise ValueError("Production launch enables only optional lanes; at least one core method is required")
        expected = set(configured) | ({evaluator} if evaluator else set())
        if set(enabled) != expected:
            raise ValueError("Production enabled_families differs from the resolved method set: "
                             f"missing={sorted(expected - set(enabled))}, "
                             f"unexpected={sorted(set(enabled) - expected)}")
    if evaluator is not None and evaluator in disabled:
        raise ValueError(f"Canonical evaluator closure {evaluator} cannot be disabled while methods are configured")
    production = enabled is not None
    methods: dict[str, ResolvedMethod] = {}
    for family, entry in configured.items():
        spec = registry.get(family)
        origin = ("campaign.capabilities",) + (("production.launch.enabled_families",) if production else ())
        lane_name = spec.lane if spec is not None else method_lane(family)
        lane = lane_name == "optional"
        reasons = ()
        if spec is None:
            alias = registry.legacy_aliases.get(family)
            reasons = ("provider_not_discovered" + (f": legacy alias {alias} is not registered" if alias else ""),)
            if production and not lane:
                raise ValueError(f"Enabled production method is not discovered: {family}")
        elif (spec.capability.availability not in {"available", "degraded"}
                or not spec.capability.runtime_bucket_id):
            reasons = (f"capability_availability={spec.capability.availability}, "
                       f"runtime_bucket_id={spec.capability.runtime_bucket_id}",)
        if production and spec is not None and spec.provider.kind == "plugin":
            _check_runtime_closure(family, spec, campaign)
        qualification, executable, drift = None, None, ()
        effective = {"timeout": effective_timeout(family, None)} if spec is None and not lane else {}
        if not campaign.require_qualification:
            from ..qualification.policy import execution_contract
            contract = execution_contract(thaw(entry["execution_contract"]))
            binding = entry
            qualification = QualificationRecord(None, "not_requested", "execution contract; not certified",
                freeze(contract["native_parameters"]), freeze(contract["output_bound_semantics"]),
                freeze(contract["control_support"]), True)
        elif lane:
            binding = entry
            effective = {"qualification": "per_tick_lane_level"}
        else:
            binding = ReceiptBinding(entry["qualification_receipt"], entry["qualification_sha256"])
            if verifier is not None:
                try:
                    qualification = verifier(family, entry)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    if not isolate_drift or family == evaluator:
                        raise  # the canonical evaluator closure stays strict
                    drift = (f"{_drift_kind(exc, entry)}: {type(exc).__name__}: {exc} "
                             "(re-verified every tick; other methods continue)",)
                    reasons = reasons + drift
                    executable = False
        if spec is not None and (not lane or not campaign.require_qualification):
            effective = {"parameters": {
                "native_api_validity": thaw(spec.parameters.native_api),
                "native_api_source": spec.parameters.native_api_source,
                "qualified_domain": thaw(qualification.qualified_domain) if qualification else None,
                "qualified_domain_check": (_check_qualified_domain(family, spec, qualification.qualified_domain)
                                           if qualification else "not_evaluated"),
                "advisory": {"search_bounds": thaw(spec.parameters.search_bounds),
                             "start_values": thaw(spec.parameters.start_values),
                             "use": "advisory start values / comparison profile; never a hidden clip"}},
                "output_bound": _output_bound(family, qualification.output_bound) if qualification else None,
                "timeout": effective_timeout(family, spec)}
            from .runtime_settings import runtime_record
            runtime_settings = runtime_record(family)
            if runtime_settings is not None:  # non-scientific runtime setting (Complexa)
                effective["runtime_settings"] = runtime_settings
        if qualification is not None:
            cap = spec.capability if spec is not None else None
            executable = bool(cap and cap.availability in {"available", "degraded"}
                              and cap.runtime_bucket_id and qualification.allowed_status)
        static_reasons = tuple(r for r in reasons if r not in drift)
        methods[family] = ResolvedMethod(family=family, state="unavailable" if static_reasons else "enabled",
                                         origin=origin, reasons=reasons, spec=spec, binding=binding,
                                         qualification=qualification, executable=executable,
                                         effective=FrozenMap(effective), lane=lane_name, drift=drift)
    if evaluator is not None:
        spec = registry.require(evaluator)
        prior = methods.get(evaluator)
        origin = ((prior.origin if prior else ()) + ("evaluator_closure",)
                  + (("production.launch.enabled_families",) if production and prior is None else ()))
        methods[evaluator] = ResolvedMethod(
            family=evaluator, state="enabled", origin=origin, reasons=prior.reasons if prior else (),
            spec=spec, binding=prior.binding if prior else None,
            qualification=prior.qualification if prior else None,
            executable=prior.executable if prior else None,
            effective=prior.effective if prior else FrozenMap({"timeout": effective_timeout(evaluator, spec)}),
            lane=spec.lane)
    for family, reason in disabled.items():
        spec = registry.get(family)
        methods[family] = ResolvedMethod(family=family, state="disabled", origin=("campaign.disabled_methods",),
                                         reasons=(reason,), spec=spec,
                                         lane=spec.lane if spec is not None else method_lane(family))
    for family, spec in registry.specs.items():
        if family not in methods:
            methods[family] = ResolvedMethod(family=family, state="omitted", origin=("discovery",), spec=spec,
                                             lane=spec.lane)
    observations = resolve_observations(registry.observations, campaign)
    return ResolvedMethodSet(goal_profile=campaign.goal_profile, mode=campaign.mode, allowlist=allowlist,
                             methods=FrozenMap(methods), observations=observations, registry=registry)


def resolve_campaign(adapter, *, registry=None) -> ResolvedMethodSet:
    """Resolution for a campaign tranche controller (adaptive or production).

    Optional lanes (the Proton pH lane; advisory observation protocols) stay
    lane-level by the lane policy of ``trex.methods.spec``.
    """
    from ..identity import digest
    from .registry import MethodRegistry
    config = adapter.config
    activation = None
    if config.get("mode") == "campaign_production":
        from ..execution.production import checked_json
        activation = checked_json(config["production_activation"])
    campaign = CampaignMethods.from_tranche_config(config, activation=activation)
    if campaign.allowlist is None:
        raise MethodAllowlistError("Campaign capabilities require a campaign goal profile")
    from ..execution.acceptance_scope import reuses_target_qualification
    verifier = ReceiptVerifier(target_profile_sha256=digest(adapter.target_profile),
                               evaluator_profile_sha256=digest(adapter.evaluator), mode=config["mode"],
                               reuse_target_qualification=reuses_target_qualification(config))
    return resolve(registry or MethodRegistry.discover(), campaign, verifier=verifier, isolate_drift=True)


__all__ = ["ALLOWLIST_BASIS", "CAMPAIGN_ALLOWLISTS", "CampaignMethods", "MethodAllowlistError",
           "QualificationRecord", "RESOLVED_METHODS_FILE", "RESOLVED_SCHEMA", "ReceiptBinding",
           "ReceiptVerifier", "ResolvedMethod", "ResolvedMethodSet", "effective_timeout", "initial_l_quota",
           "resolve", "resolve_campaign", "resolve_observations"]
