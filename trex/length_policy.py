"""Explicit binder-length domains and the recorded request of one generator launch.

Three different things, never collapsed into one number:

1. native API validity – what the method/adapter accepts (plugin manifest
   ``length_range``; BindCraft2 ``method.json``; Complexa: the pinned runtime's
   per-target registry);
2. qualified domain – the length range a matching qualification execution
   covered (receipt ``length_domain`` or ``native_parameters`` length rules;
   ``undeclared`` when the receipt is silent). A generator dispatch fails closed
   unless its qualification receipt declares it (effective = search domain ∩
   qualified domain);
3. campaign search domain – ``execution.binder_length_limits`` (a layer), and
   the *search request*: the campaign's declared ``execution.binder_length_request``
   (all methods or per family), else the target's own entry in the explicit
   per-target table (``controller.LENGTHS_PER_TARGET``), else (Complexa) the
   pinned runtime registry, else the default search domain [80, 150] for a
   target without its own entry (applied explicitly and recorded as
   ``d28_search_domain`` with ``target_specific_entry: false``).

The *request* is the search request unless the candidate states its own:
BindCraft2 ``target_length_min/max`` (both bounds replace the search request
and are checked against the layers; one bound is combined with it exactly as the
backend does), or, for an exact-length method, ``binder_length`` (chosen inside
the search request's effective domain). The effective request is the
intersection of every declared layer; an empty intersection fails the launch. A
candidate's explicit request is never clipped (it must already lie inside every
layer). An exact-length method (PXDesign; ESMFold2-design) receives one length:
the candidate's explicit integer ``binder_length`` (validated inside search
request ∩ native ∩ qualified ∩ campaign limits; under the ``modern_reasoning``
profiles, inside native ∩ qualified ∩ campaign limits, the request being the
initial default; ``request_source=candidate_exact``, the search request and the
checked domain recorded with ``exact_choice``) or a single-length effective
domain; there is no resampling at dispatch. The candidate builder resolves
delegated exact lengths before ranking. Receipts record
``"profile": "campaign"``.

Precedence of the three rules at one dispatch (``dispatch_request``):
the qualified layer must be declared, then the search request is resolved
(campaign → target entry → default search domain), then the exact length is
validated inside the resulting effective domain. Every input, layer and choice
is recorded in ``trex_length_request.json``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .design_contracts import SUBMISSION_CHAIN_LENGTH as SUBMISSION_ELIGIBILITY  # noqa: E402
# Campaign search domain of a target without its own length entry, applied
# explicitly and recorded.
D28_UNLISTED_TARGET_SEARCH_DOMAIN = (80, 150)
D28_SOURCE = "d28_original_unlisted_target_default"
# Per-target binder length search ranges (inclusive). ``trex.controller`` re-exports this
# table; it lives here so lower-layer modules can read it without importing the controller.
LENGTHS_PER_TARGET: dict[str, tuple[int, int]] = {
    "05_CD45": (80, 200),
    "23_BetV1": (70, 185),
    "30_SC2RBD": (80, 120),
    # Official Proteina-Complexa Table 4 target variants.
    "28_HER2_AAV": (60, 100),
    "26_CbAgo": (70, 160),
    "31_IL7RA": (50, 120),
    "32_PDL1_ALPHA_REPACK": (50, 120),
    "36_VEGFA": (50, 140),
    # Alternate target IDs, accepted for replay and offline analysis only.
    "27_HER2_AAV": (60, 100),
    "25_CbAgo": (70, 160),
    "02_PDL1": (64, 155),
}
REQUEST_ENV = "TREX_BINDER_LENGTH_REQUEST"
RECEIPT_NAME = "trex_length_request.json"
RECEIPT_SCHEMA = "trex.length-request.v1"
# At dispatch the resolved candidate carries one integer and the backend receives (L, L).
EXACT_LENGTH_PARAMETER = "binder_length"
CANDIDATE_SOURCES = frozenset({"candidate", "candidate_partial", "candidate_exact"})

COMPLEXA_MODE = "native_registry"
# Offline policy queries for bundled methods can run without their optional adapters.
OFFLINE_EXACT_FAMILIES = frozenset({"esmfold2_design", "pxdesign"})


class LengthPolicyError(ValueError):
    """No admissible explicit length request; the launch must not start."""


@dataclass(frozen=True)
class LengthDomain:
    lo: int
    hi: int
    source: str

    def __post_init__(self):
        if (type(self.lo) is not int or type(self.hi) is not int or self.lo < 1 or self.lo > self.hi):
            raise LengthPolicyError(f"Invalid length domain {self.lo}..{self.hi} from {self.source}")

    def as_dict(self) -> dict:
        return {"range": [self.lo, self.hi], "source": self.source}

    def contains(self, other: "LengthDomain") -> bool:
        return self.lo <= other.lo and other.hi <= self.hi


def intersect(domains: list[LengthDomain]) -> LengthDomain:
    if not domains:
        raise LengthPolicyError("No length domain declared")
    lo, hi = max(d.lo for d in domains), min(d.hi for d in domains)
    if lo > hi:
        raise LengthPolicyError("empty_length_intersection: " + "; ".join(
            f"{d.source}={d.lo}..{d.hi}" for d in domains))
    return LengthDomain(lo, hi, "intersection(" + ",".join(d.source for d in domains) + ")")


def request_mode(family: str) -> str:
    """How ``family`` turns a request into lengths (the campaign length contract).

    The method registry advertises this contract (an exact method gets the
    ``binder_length`` native parameter).
    """
    if family.startswith("complexa_"):
        return COMPLEXA_MODE
    from .backend_extensions import get_backend_adapter
    adapter = get_backend_adapter(family)
    if adapter is not None:
        return "exact" if adapter.exact_binder_length_range is not None else "native_range_sampling"
    if family in OFFLINE_EXACT_FAMILIES:
        return "exact"
    return "native_range_sampling"


def requires_qualified_domain(family: str, *, registry=None) -> bool:
    """Does a de novo launch of ``family`` get a length request (and so need a declared
    qualified domain)? Unknown families (plugin not loaded in this process) are treated as generators."""
    if registry is None:
        from .capability_registry import default_registry
        registry = default_registry()
    capability = registry.get(family)
    if capability is not None:
        return capability.role == "generator" and not capability.requires_parent_pdb
    try:
        from .methods.catalog import definition_for
        return definition_for(family).spec["role"] == "generator"
    except Exception:  # noqa: BLE001 - not a native-method plugin here: fail closed
        return True


# ---------------------------------------------------------------------------
# Layer 2: native API validity (read from the existing metadata locations).
# ---------------------------------------------------------------------------

def native_api_domain(family: str, *, registry=None) -> LengthDomain | None:
    if family.startswith("complexa_"):
        return None  # per-target native registry; see complexa_registry_domain
    from .backend_extensions import get_backend_adapter
    adapter = get_backend_adapter(family)
    if adapter is not None and adapter.exact_binder_length_range is not None:
        return LengthDomain(*adapter.exact_binder_length_range, f"plugin_manifest:{family}.length_range")
    if family == "bindcraft2":
        if registry is None:
            from .capability_registry import default_registry
            registry = default_registry()
        capability = registry.get(family)
        allowed = getattr(capability, "allowed_params", {}) or {}
        lo, hi = allowed.get("target_length_min"), allowed.get("target_length_max")
        if isinstance(lo, tuple) and isinstance(hi, tuple):
            label = "capability_registry.allowed_params (BindCraft2 method.json target_length_min/max)"
            return LengthDomain(int(lo[0]), int(hi[1]), label)
        return None
    try:
        from .methods.catalog import definition_for
        limits = definition_for(family).spec.get("length_range")
    except Exception:  # noqa: BLE001 - not a native-method plugin / not loaded
        return None
    if isinstance(limits, list) and len(limits) == 2:
        return LengthDomain(int(limits[0]), int(limits[1]), f"plugin_manifest:{family}.length_range")
    return None


def complexa_registry_domain(repo: Path, target_id: str) -> LengthDomain | None:
    """The pinned Complexa runtime's binder_length for one target (the request)."""
    import yaml
    from .backends.complexa_config import config_directory
    path = config_directory(repo) / "targets/targets_dict.yaml"
    try:
        registry = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return None
    table = registry.get("target_dict_cfg", registry) if isinstance(registry, dict) else None
    entry = table.get(target_id) if isinstance(table, dict) else None
    lengths = entry.get("binder_length") if isinstance(entry, dict) else None
    if isinstance(lengths, list) and len(lengths) == 2 and all(type(n) is int for n in lengths):
        return LengthDomain(lengths[0], lengths[1], f"complexa_native_registry:{target_id}")
    return None


# ---------------------------------------------------------------------------
# Layer 3: qualified domain (qualification receipts).
# ---------------------------------------------------------------------------

def qualified_domain(entry: Mapping[str, Any] | None) -> LengthDomain | None:
    """From a capability/receipt entry: explicit ``length_domain`` or length rules.

    A malformed declaration fails closed (LengthPolicyError), never "undeclared".
    """
    try:
        return _qualified_domain(entry)
    except LengthPolicyError:
        raise
    except (TypeError, ValueError, AttributeError) as exc:
        raise LengthPolicyError(f"qualified_length_domain_malformed: {type(exc).__name__}: {exc}") from exc


def _qualified_domain(entry: Mapping[str, Any] | None) -> LengthDomain | None:
    if not isinstance(entry, Mapping):
        return None
    explicit = entry.get("length_domain")
    if isinstance(explicit, Mapping) and {"minimum", "maximum"} <= set(explicit):
        return LengthDomain(int(explicit["minimum"]), int(explicit["maximum"]), "qualification_receipt.length_domain")
    rules = entry.get("native_parameters") or {}
    if not isinstance(rules, Mapping):
        raise LengthPolicyError("qualified_length_domain_malformed: native_parameters is not a mapping")
    lo, hi = rules.get("target_length_min"), rules.get("target_length_max")
    if isinstance(lo, Mapping) and isinstance(hi, Mapping) and "minimum" in lo and "maximum" in hi:
        return LengthDomain(int(lo["minimum"]), int(hi["maximum"]),
                            "qualification_receipt.native_parameters.target_length_min/max")
    rule = rules.get("binder_length")
    if isinstance(rule, Mapping) and "minimum" in rule and "maximum" in rule:
        return LengthDomain(int(rule["minimum"]), int(rule["maximum"]),
                            "qualification_receipt.native_parameters.binder_length")
    return None


def qualified_domain_from_config(config: Mapping[str, Any] | None, family: str) -> tuple[LengthDomain | None, str]:
    """Read the family's qualification receipt from a config's ``campaign.capabilities``."""
    capability = (((config or {}).get("campaign") or {}).get("capabilities") or {}).get(family)
    if not capability:
        return None, "no_qualification_receipt_configured"
    try:
        from .qualification.policy import required
        receipt = (json.loads(Path(capability["qualification_receipt"]).read_text()) if required(config)
                   else capability["execution_contract"])
    except (OSError, ValueError, KeyError, TypeError):
        return None, "qualification_receipt_unreadable"
    domain = qualified_domain(receipt)
    return domain, "declared" if domain else "undeclared_in_receipt"


# ---------------------------------------------------------------------------
# Layer 4 and request sources.
# ---------------------------------------------------------------------------

def campaign_domain() -> LengthDomain | None:
    from .design_contracts import active_length_limits
    limits = active_length_limits()
    return LengthDomain(limits[0], limits[1], "execution.binder_length_limits") if limits else None


def parse_request_declaration(raw: Any) -> dict[str, list[int]]:
    """``[lo, hi]`` for every method or ``{"default": [lo, hi], "<family>": [lo, hi]}``."""
    from .design_contracts import length_range
    if raw is None:
        return {}
    if isinstance(raw, (list, tuple)):
        return {"default": list(length_range(list(raw), limits=SUBMISSION_ELIGIBILITY))}
    if isinstance(raw, Mapping) and raw:
        out = {}
        for key, value in raw.items():
            if not isinstance(key, str) or not key:
                raise ValueError("binder_length_request keys must be method families or 'default'")
            out[key] = list(length_range(list(value), limits=SUBMISSION_ELIGIBILITY))
        return out
    raise ValueError("binder_length_request must be [lo, hi] or a family mapping")


def declared_requests() -> dict[str, list[int]]:
    raw = os.environ.get(REQUEST_ENV, "").strip()
    if not raw:
        return {}
    try:
        return parse_request_declaration(json.loads(raw))
    except (ValueError, TypeError) as exc:
        raise LengthPolicyError(f"Invalid {REQUEST_ENV}: {exc}") from exc


def candidate_length_range(config_delta: Mapping[str, Any]) -> LengthDomain | None:
    if "target_length_min" not in config_delta and "target_length_max" not in config_delta:
        return None
    if not {"target_length_min", "target_length_max"} <= set(config_delta):
        return None  # one-sided; the backend combines it with the default (recorded there)
    lo, hi = config_delta["target_length_min"], config_delta["target_length_max"]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v for v in (lo, hi)):
        raise LengthPolicyError("Candidate length request must be integers")
    return LengthDomain(int(lo), int(hi), "candidate.config_delta.target_length_min/max")


def _exact_candidate_request(config_delta: Mapping[str, Any]) -> LengthDomain | None:
    """The candidate's chosen exact length for an exact-length method, if given."""
    if EXACT_LENGTH_PARAMETER not in config_delta:
        return None
    value = config_delta[EXACT_LENGTH_PARAMETER]
    if isinstance(value, bool) or type(value) is not int:
        raise LengthPolicyError(f"Candidate {EXACT_LENGTH_PARAMETER} must be one integer length")
    return LengthDomain(value, value, f"candidate.config_delta.{EXACT_LENGTH_PARAMETER}")


def launch_config_delta(config_delta: Mapping[str, Any], request: "LengthRequest | None") -> dict:
    """The method's own settings: a consumed exact-length choice travels as the length range."""
    delta = dict(config_delta or {})
    if request is not None and request.receipt.get("request_source") == "candidate_exact":
        delta.pop(EXACT_LENGTH_PARAMETER, None)
    return delta


@dataclass(frozen=True)
class LengthRequest:
    family: str
    mode: str
    requested: tuple[int, int]
    receipt: dict

    def write(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / RECEIPT_NAME
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.receipt, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
        return path


def search_request(family: str, *, target_id: str, mode: str,
                   declared: Mapping[str, list[int]],
                   table: Mapping[str, tuple[int, int]] | None = None,
                   complexa_registry: LengthDomain | None = None) -> tuple[LengthDomain, str]:
    """The campaign search request and its source kind (precedence in the module docstring).

    Explicit campaign declaration → the target's own per-target entry → the pinned
    Complexa registry → default search domain.
    """
    if family in declared or "default" in declared:
        key = family if family in declared else "default"
        return LengthDomain(*declared[key], f"execution.binder_length_request[{key}]"), "campaign_declaration"
    if table is not None and target_id in table:
        lo, hi = table[target_id]
        return LengthDomain(int(lo), int(hi), f"controller.LENGTHS_PER_TARGET[{target_id}]"), "per_target_table"
    if mode == COMPLEXA_MODE and complexa_registry is not None:
        # The pinned runtime registry is itself an explicit, hash-pinned request.
        return complexa_registry, "complexa_native_registry"
    # Explicit, recorded default search domain for a target without its own
    # entry (not a target-specific length).
    return LengthDomain(*D28_UNLISTED_TARGET_SEARCH_DOMAIN, D28_SOURCE), "d28_search_domain"


def _d34_search_space_choice() -> bool:
    """True when the exact length may be chosen anywhere in the search space (``modern_reasoning``
    profiles); otherwise the choice stays inside the search request."""
    from .campaign_profiles import modern_reasoning
    return modern_reasoning()


def resolve_request(family: str, *, target_id: str, config_delta: Mapping[str, Any] | None = None,
                    table: Mapping[str, tuple[int, int]] | None = None,
                    native: LengthDomain | None = None,
                    qualified: LengthDomain | None = None, qualified_status: str = "undeclared",
                    campaign: LengthDomain | None = None,
                    complexa_registry: LengthDomain | None = None) -> LengthRequest:
    mode = request_mode(family)
    delta = dict(config_delta or {})
    explicit = (candidate_length_range(delta)
                if family == "bindcraft2" else None)
    # An exact-length method's resolved candidate length; its type is
    # validated here, its value below against the effective domain of the search request.
    exact = _exact_candidate_request(delta) if mode == "exact" else None
    search, search_source = search_request(family, target_id=target_id, mode=mode,
                                           declared=declared_requests(), table=table,
                                           complexa_registry=complexa_registry)
    if explicit is not None:
        request, request_source = explicit, "candidate"
    else:
        request, request_source = search, search_source
    layers = [d for d in (native, qualified, campaign) if d is not None]
    receipt = {"schema": RECEIPT_SCHEMA, "family": family, "target_id": target_id, "mode": mode,
               "request": request.as_dict(), "request_source": request_source,
               "native_api_domain": native.as_dict() if native else {"status": "undeclared"},
               "qualified_domain": qualified.as_dict() if qualified else {"status": qualified_status},
               "campaign_search_domain": campaign.as_dict() if campaign else {"status": "undeclared"},
               "submission_eligibility": {"range": list(SUBMISSION_ELIGIBILITY),
                                           "applied_at": "export_only_never_narrows_generation"},
               "profile": "campaign"}
    if search_source == "d28_search_domain" and request_source != "candidate":
        # Recorded whenever the default search domain bounds this launch: as the request, as the base of
        # a one-sided candidate request, or as the domain of an exact-length choice.
        receipt["d28_search_domain"] = {
            **search.as_dict(), "decision": "default_search_domain", "target_specific_entry": False,
            "applies_to": "campaign target without a candidate, execution.binder_length_request "
                          "or controller.LENGTHS_PER_TARGET length request",
            "origin": "original T-REX controller LENGTHS_PER_TARGET.get(target_id, (80, 150))"}
    if mode == COMPLEXA_MODE:
        # Complexa requests its pinned runtime registry length; T-REX verifies that
        # it is admissible, never rewrites it.
        if complexa_registry is None:
            raise LengthPolicyError(f"complexa_registry_length_unavailable: {target_id}")
        bounds = layers if request_source == "complexa_native_registry" else [request, *layers]
        allowed = intersect(bounds) if bounds else complexa_registry
        admissible = allowed.contains(complexa_registry)
        if not admissible:
            raise LengthPolicyError(f"complexa_registry_outside_declared_domains: "
                                    f"{complexa_registry.lo}..{complexa_registry.hi} not within "
                                    f"{allowed.lo}..{allowed.hi} ({allowed.source})")
        receipt.update(effective=complexa_registry.as_dict(),
                       admissible_domain=allowed.as_dict(),
                       registry_within_declared_domains=admissible)
        return LengthRequest(family, mode, (complexa_registry.lo, complexa_registry.hi), receipt)
    partial = ({k: delta[k] for k in ("target_length_min", "target_length_max") if k in delta}
               if family == "bindcraft2" and request_source != "candidate"
               else {})
    if partial:
        # One-sided candidate request: the backend fills the other bound from the
        # passed range, so validate exactly that combination (never clipped).
        base = intersect([request, *layers])
        for value in partial.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
                raise LengthPolicyError("Candidate length request must be integers")
        combined = (int(partial.get("target_length_min", base.lo)), int(partial.get("target_length_max", base.hi)))
        if combined[0] > combined[1]:
            raise LengthPolicyError(f"candidate_length_request_inverted: {combined[0]}..{combined[1]}")
        request = LengthDomain(*combined, f"candidate.config_delta(partial)+{request.source}")
        request_source = "candidate_partial"
        receipt.update(request=request.as_dict(), request_source=request_source)
    if request_source in CANDIDATE_SOURCES:
        for layer in layers:
            if not layer.contains(request):
                raise LengthPolicyError(f"candidate_length_request_outside_domain: "
                                        f"{request.lo}..{request.hi} not within {layer.source} "
                                        f"{layer.lo}..{layer.hi} (never clipped)")
        effective = request
    elif exact is not None and _d34_search_space_choice():
        # ``modern_reasoning`` profiles: the LLM chooses the exact length inside the search space
        # (native ∩ qualified ∩ campaign limits); the declared request is the
        # initial default range of range methods, not a bound on the choice.
        effective = intersect(layers) if layers else request
        receipt["exact_choice_rule"] = "search_space"
    else:
        effective = intersect([request, *layers])
    choice = None
    if exact is not None:
        # The resolved candidate length must lie inside the effective domain of
        # the search request (search ∩ native ∩ qualified ∩ campaign limits); never
        # clipped, never replaced by a midpoint. It then is the launch request
        # (request_source=candidate_exact); the search request it was chosen in and
        # the domain it was checked against stay recorded.
        if not effective.contains(exact):
            raise LengthPolicyError(f"candidate_length_request_outside_domain: {EXACT_LENGTH_PARAMETER} {exact.lo} "
                                    f"not within {effective.source} {effective.lo}..{effective.hi} (never clipped)")
        choice = {"rule": "candidate_exact_request", "parameter": EXACT_LENGTH_PARAMETER,
                  "from": [effective.lo, effective.hi], "chosen": exact.lo}
        receipt["search_request"] = {**request.as_dict(), "request_source": request_source}
        receipt["exact_choice_domain"] = effective.as_dict()
        request, request_source, effective = exact, "candidate_exact", exact
        receipt.update(request=request.as_dict(), request_source=request_source)
    elif mode == "exact" and effective.lo != effective.hi:
        raise LengthPolicyError(f"exact_length_required: {family} takes one binder length; effective "
                                f"domain {effective.lo}..{effective.hi} ({effective.source}) requires a "
                                f"resolved integer {EXACT_LENGTH_PARAMETER} before dispatch")
    receipt.update(effective={"range": [effective.lo, effective.hi], "source": effective.source},
                   narrowed_from_request=(effective.lo, effective.hi) != (request.lo, request.hi),
                   exact_choice=choice)
    if request_source not in CANDIDATE_SOURCES and family == "bindcraft2" and (
            "target_length_min" in delta or "target_length_max" in delta):
        receipt["candidate_length_parameters"] = {
            k: delta[k] for k in ("target_length_min", "target_length_max") if k in delta}
        receipt["candidate_length_handling"] = "combined_and_recorded_by_backend_launch_metadata"
    return LengthRequest(family, mode, (effective.lo, effective.hi), receipt)


def exact_length_proposal_rule(family, config, target_id, table, native_rule):
    """Publish the dispatch bounds and the inclusive range for a delegated proposal."""
    qualified, status = qualified_domain_from_config(config, family)
    if qualified is None:
        raise LengthPolicyError(f"qualified_length_domain_{status}: {family} on {target_id}")
    search, _ = search_request(family, target_id=target_id, mode="exact",
                               declared=declared_requests(), table=table)
    if native_rule is None:
        # Some execution contracts declare only length_domain. The controller
        # supplies this candidate parameter and consumes it before backend launch.
        native_rule = {"type": "integer", "minimum": qualified.lo, "maximum": qualified.hi}
    if native_rule.get("type") != "integer" or not {"minimum", "maximum"} <= native_rule.keys():
        raise LengthPolicyError(f"{family} capability is missing its integer binder_length domain")
    layers = [qualified, LengthDomain(native_rule["minimum"], native_rule["maximum"], "native_parameters")]
    layers.extend(layer for layer in (native_api_domain(family), campaign_domain()) if layer is not None)
    allowed = intersect(layers if _d34_search_space_choice() else [search, *layers])
    lo, hi = max(search.lo, allowed.lo), min(search.hi, allowed.hi)
    return {**native_rule, "required": True, "minimum": allowed.lo, "maximum": allowed.hi,
            "proposal_sampling_range": [lo, hi] if lo <= hi else [],
            "description": "Propose an integer, inclusive [min,max], or omit to sample within proposal_sampling_range. The built candidate contains one integer."}


def materialize_exact_length(values, rule, *, seed, proposal_key):
    """Keep an explicit integer or deterministically sample a delegated length."""
    from random import Random
    from .identity import digest

    if "binder_length" in values and type(values["binder_length"]) is int:
        return values  # native_parameters validates its bounds
    bounds = rule["proposal_sampling_range"]
    if not bounds:
        raise LengthPolicyError("No admissible binder length sampling range; specify an allowed integer")
    domain = LengthDomain(*bounds, "campaign sampling range")
    if "binder_length" in values:
        requested = values["binder_length"]
        if not isinstance(requested, list) or len(requested) != 2:
            raise LengthPolicyError("binder_length must be an integer or inclusive [min,max]")
        domain = intersect([domain, LengthDomain(*requested, "proposal binder_length")])
    rng = Random(digest([seed, proposal_key]))
    return {**values, "binder_length": rng.randint(domain.lo, domain.hi)}


def dispatch_request(candidate, *, target_id: str, table: Mapping[str, tuple[int, int]],
                     tranche_config: Mapping[str, Any] | None = None,
                     complexa_repo: Path | None = None) -> LengthRequest | None:
    """Controller hook: None for non-generators (redesign/refilter keep parent lengths)."""
    from .campaign_profiles import goal_profile
    from .capability_registry import default_registry
    registry = default_registry()
    family = candidate.method_family
    capability = registry.get(family)
    if capability is None or capability.role != "generator" or capability.requires_parent_pdb:
        return None
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    qualified, status = qualified_domain_from_config(tranche_config, family)
    if qualified is None:
        # Checked first: an undeclared qualified layer would silently
        # widen the effective domain to native ∩ search (and so the domain an exact
        # length is chosen in); no launch runs without it, whatever the search
        # request (campaign, target entry or default domain) or the candidate's length.
        raise LengthPolicyError(
            f"qualified_length_domain_{status}: {family} on {target_id}; campaign qualification receipts must "
            "declare length_domain {minimum, maximum} (or native_parameters length rules)")
    return resolve_request(
        family, target_id=target_id, config_delta=candidate.config_delta, table=table,
        native=native_api_domain(family, registry=registry),
        qualified=qualified, qualified_status=status, campaign=campaign_domain(),
        complexa_registry=(complexa_registry_domain(complexa_repo, target_id)
                           if family.startswith("complexa_") and complexa_repo is not None else None))


__all__ = [
    "SUBMISSION_ELIGIBILITY", "D28_SOURCE", "D28_UNLISTED_TARGET_SEARCH_DOMAIN", "EXACT_LENGTH_PARAMETER",
    "LengthDomain", "LengthPolicyError", "LengthRequest",
    "campaign_domain", "complexa_registry_domain", "declared_requests", "dispatch_request",
    "intersect", "launch_config_delta", "native_api_domain", "parse_request_declaration", "qualified_domain",
    "qualified_domain_from_config", "request_mode", "requires_qualified_domain", "resolve_request",
    "search_request",
]
