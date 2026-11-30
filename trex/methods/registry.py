"""One side-effect-free discovery of every method definition.

Sources, all read through compatibility factories (no second copy of the data):

* built-in families: ``capability_registry.builtin_capabilities`` plus the
  budget tables (Table S8 start values) and timeout tables;
* plugin families: the cached ``trex.backends`` discovery
  (entry points and ``TREX_BACKEND_PLUGINS``) and each ``BackendAdapter`` /
  native manifest;
* provider aliases: ``trex.methods.catalog.LEGACY_PROVIDERS`` (names only;
  an alias package is never imported merely to be listed);
* method cards: the packaged ``method_context.cards`` (hash and bytes kept);
* observation protocols: canonical L profiles as ``role=observation`` entries.

Discovery never mutates global state (``default_registry`` keeps its own
budget-table injection) and never imports torch/jax/CUDA. A built-in/plugin collision, a plugin/alias definition conflict,
a duplicate card or a method/observation ID collision is an error, never last-wins.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from .spec import (
    BudgetPolicy, CapabilityDefaults, DuplicateMethodError, FrozenMap,
    InputContract, MethodCard, MethodCollisionError, MethodSpec, MethodSpecError, OutputContract, ParameterDomain,
    ParameterSchema, ProgressPolicy, ProviderIdentity, ResourcePolicy, UnknownMethodError,
    canonical_digest,
)
# The observation specs live in the low-level trex.methods.observation_specs;
# re-exported here under the same names.
from .observation_specs import (_ADVISORY_EVALUATOR_FAMILY, _ADVISORY_INPUT,  # noqa: F401
                                _advisory_observation_specs, _observation_specs, observation_specs)

REPO_ROOT = Path(__file__).resolve().parents[2]
DISCOVERY_ENVIRONMENT = ("TREX_BACKEND_PLUGINS", "TREX_DISABLE_ENTRYPOINT_BACKENDS",
                         "TREX_OFFICIAL_BINDER_DEFAULTS", "TREX_METHOD_SEARCH_PROFILE",
                         "TREX_CAMPAIGN_GOAL_PROFILE")

# Labels only (engine group / native variant); never used to infer a role.
_BUILTIN_GROUPS = {
    "complexa_beam": ("complexa", "beam_search"),
    "complexa_best_of_n": ("complexa", "best_of_n"),
    "complexa_fk_steering": ("complexa", "fk_steering"),
    "complexa_mcts": ("complexa", "mcts"),
    "proteinmpnn_redesign": ("proteinmpnn", None),
    "structure_refilter": ("canonical_af2_verifier", None),
}
# Built-in parsers that emit a native ``final_emission_ordinal``
# (``native_final_emission_order_v1``). ``source`` is the parser's own
# ``final_emission_ordinal_source`` label (EMISSION_SOURCE in
# trex/output_parsers/complexa.py); ProteinMPNN stamps no source bin, so its
# label describes the parser's append order. ``coverage``: ``all_finals``, or
# ``finals_with_native_row`` when finals without that native row keep the
# tranche content-hash fallback. Undeclared families (None) always
# use the fallback. Plugins declare theirs on the adapter (``BackendAdapter.emission_ordinal``).
EMISSION_ORDINAL_COVERAGE = frozenset({"all_finals", "finals_with_native_row"})
_COMPLEXA_EMISSION = {"source": "complexa_rewards_csv_row_order", "coverage": "all_finals"}
_BUILTIN_EMISSION_ORDINAL = {
    "proteinmpnn_redesign": {"source": "proteinmpnn_sorted_fasta_sample_order", "coverage": "all_finals"},
    "complexa_beam": _COMPLEXA_EMISSION,
    "complexa_best_of_n": _COMPLEXA_EMISSION,
    "complexa_fk_steering": _COMPLEXA_EMISSION,
    "complexa_mcts": _COMPLEXA_EMISSION,
}


def _emission_fields(declaration) -> dict:
    """OutputContract fields from an emission-ordinal declaration (None = undeclared)."""
    if declaration is None:
        return {}
    if (not isinstance(declaration, dict) or set(declaration) != {"source", "coverage"}
            or not isinstance(declaration["source"], str) or not declaration["source"]
            or declaration["coverage"] not in EMISSION_ORDINAL_COVERAGE):
        raise MethodSpecError(f"invalid emission ordinal declaration: {declaration!r}")
    return {"emission_ordinal_supported": True, "emission_ordinal_source": declaration["source"],
            "emission_ordinal_coverage": declaration["coverage"]}
# Host (built-in/observation) code is pinned by the run's source manifest
# (production runtime_closure_v2); their frozen identity is the resolved spec
# content itself. Plugin providers additionally carry a package source digest.


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(root: Path) -> str:
    """Same file rule as ``NativeMethod.source_hash`` (.py/.json, no caches)."""
    if root.is_file():
        files = {root.name: _sha256(root)}
    else:
        files = {str(p.relative_to(root)): _sha256(p) for p in sorted(root.rglob("*"))
                 if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _relative(path: Path) -> str | None:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return None


def _location(package_dir: Path | None, source_sha256: str | None = None) -> dict:
    if package_dir is None:
        return {"package_root": None, "plugin_package": None, "source_sha256": None}
    relative = _relative(package_dir)
    parts = Path(relative).parts if relative else ()
    plugin = parts[1] if len(parts) > 1 and parts[0] == "plugins" else None
    if relative is None and package_dir.name.startswith("trex_"):
        # Installed outside this checkout: same naming rule as catalog.import_plugin.
        plugin = "trex-" + package_dir.name[5:].replace("_", "-")
    return {"package_root": relative, "plugin_package": plugin,
            "source_sha256": source_sha256 or _tree_digest(package_dir)}


def _module_package_dir(module_name: str) -> Path | None:
    """trex_<name> plugins: the whole top-level package; otherwise the module's own package."""
    top = module_name.split(".")[0]
    package = top if top.startswith("trex_") else module_name.rpartition(".")[0]
    owner = sys.modules.get(package) if package else sys.modules.get(module_name)
    location = getattr(owner, "__file__", None)
    if not location:
        return None
    location = Path(location)
    return location.parent if location.name == "__init__.py" else location


def method_card_catalog() -> tuple[MethodCard, ...]:
    """All packaged compact method cards in their packaged order (hashes unchecked here)."""
    from ..campaign_contract import specification
    from ..campaign_profiles import goal_profile, STRUCTURAL_GOAL_PROFILE
    if goal_profile() == STRUCTURAL_GOAL_PROFILE:
        from ..structural_campaign import method_context
        bodies = method_context()['cards']
    else:
        bodies = specification()["method_context"]["cards"]
    seen, cards = set(), []
    for body in bodies:
        family = body["method_family"]
        if family in seen:
            raise DuplicateMethodError(f"duplicate method card for {family}")
        seen.add(family)
        cards.append(MethodCard(family=family, body=FrozenMap(body)))
    return tuple(cards)


def _domains(allowed: dict, integers) -> FrozenMap:
    return FrozenMap((name, ParameterDomain.from_legacy(value, integer=name in integers))
                     for name, value in allowed.items())


def _capability_defaults(cap) -> CapabilityDefaults:
    return CapabilityDefaults(operator_id=cap.default_operator_id, lane_id=cap.default_lane_id,
                              cost_class=cap.default_cost_class, runtime_bucket_id=cap.runtime_bucket_id,
                              availability=cap.availability, notes=cap.notes,
                              preflight_declared=cap.preflight is not None)


def _builtin_spec(family: str, cap, card: MethodCard | None) -> MethodSpec:
    from .. import capability_registry as registry
    from ..campaign.runtime import timeouts
    defaults = registry._eval_budget_defaults(family)
    formula = registry._eval_budget_formula(family)
    if family in timeouts.COMPLEXA_FAMILIES:
        progress = ProgressPolicy(None, "hard_ceiling;complexa_refinement_extension_opt_in")
    else:
        progress = ProgressPolicy(None, "hard_ceiling")
    group, variant = _BUILTIN_GROUPS.get(family, (family, None))
    return MethodSpec(
        family_id=family, role=cap.role, method_group=group, variant=variant,
        provider=ProviderIdentity(kind="builtin", provider="trex.capability_registry:builtin_capabilities",
                                  origin="builtin", module="trex.capability_registry", package_root="trex"),
        inputs=InputContract(requires_parent_pdb=cap.requires_parent_pdb),
        capability=_capability_defaults(cap),
        parameters=ParameterSchema(native_api=None, native_api_source="undeclared:builtin_executor_validates_in_code",
                                   search_bounds=_domains(cap.allowed_params, cap.integer_params),
                                   integer_params=frozenset(cap.integer_params), start_values=FrozenMap(defaults)),
        budget=BudgetPolicy(formula=formula, parameters=tuple(defaults), defaults=FrozenMap(defaults),
                            cap=registry.eval_budget_cap(family),
                            default_budget=registry.compute_eval_budget(family, {}) if formula else None),
        resources=ResourcePolicy(reference_runtime_s=timeouts.FAMILY_TIMEOUT_S.get(family),
                                 hard_ceiling_s=timeouts.HARD_CEILING_S.get(family, timeouts.DEFAULT_HARD_CEILING_S),
                                 hard_ceiling_source=("builtin:HARD_CEILING_S" if family in timeouts.HARD_CEILING_S
                                                      else "default:DEFAULT_HARD_CEILING_S")),
        progress=progress,
        outputs=OutputContract(outputs_diagnostic_only=cap.outputs_diagnostic_only,
                               **_emission_fields(_BUILTIN_EMISSION_ORDINAL.get(family))),
        card=card, legacy_capability=cap,
    )


def _plugin_group(family: str, module: str | None, native: dict) -> str:
    """Engine label: the trex_<name> provider package, else the family itself."""
    source = (native.get("native_provider") or module or "").partition(":")[0]
    top = source.split(".")[0]
    return top[5:] if top.startswith("trex_") else family


def _plugin_spec(family: str, adapter, cap, origin: str, card: MethodCard | None,
                 aliases: dict) -> MethodSpec:
    from .catalog import NativeMethod
    from ..campaign.runtime import timeouts
    provider = origin.split("=", 1)[1] if origin.startswith("entrypoint:") else origin.partition(":")[2]
    module = provider.partition(":")[0] or None
    definition = adapter.native_definition
    native = {}
    start_values = dict(adapter.budget_defaults)
    length_range = None
    if isinstance(definition, NativeMethod):
        from ..backend_manifest import load_manifest
        data, _, manifest_defaults, _ = load_manifest(definition.manifest)
        location = _location(definition.manifest.parent, definition.source_hash())
        native = {"native_provider": definition.provider, "native_revision": data.get("source_revision"),
                  "manifest_sha256": _sha256(definition.manifest)}
        start_values = manifest_defaults
        length_range = tuple(data["length_range"]) if data.get("length_range") else None
        native_source = f"manifest:{data['schema']}"
    else:
        location = _location(_module_package_dir(module) if module else None)
        native_source = "adapter_capability"
    alias = aliases.get(family)
    if alias is not None and native.get("native_provider") != alias:
        raise MethodCollisionError(
            f"method {family!r} from {origin} conflicts with legacy alias {alias}; "
            "one family must have one definition")
    base = adapter.capability  # the adapter's own declared domain, before search profiles
    native_api = _domains(base.allowed_params, base.integer_params)
    from ..length_policy import EXACT_LENGTH_PARAMETER
    if adapter.exact_binder_length_range is not None:
        length_range = adapter.exact_binder_length_range
        # The exact length is a native API input (manifest length_range), chosen
        # per launch by the candidate and consumed by the length policy.
        native_api = FrozenMap({**dict(native_api), EXACT_LENGTH_PARAMETER: ParameterDomain(
            "range", low=length_range[0], high=length_range[1], integer=True)})
        native_source += f"+length_range:{EXACT_LENGTH_PARAMETER}"
    support = dict(adapter.target_support or {})
    hard = timeouts.HARD_CEILING_S.get(family, adapter.hard_ceiling_seconds)
    return MethodSpec(
        family_id=family, role=cap.role, method_group=_plugin_group(family, module, native), variant=None,
        provider=ProviderIdentity(kind="plugin", provider=provider, origin=origin, module=module,
                                  legacy_alias=alias, **location, **native),
        inputs=InputContract(requires_parent_pdb=cap.requires_parent_pdb,
                             target_support=FrozenMap(support) if support else None,
                             length_range=length_range, conditioning=support.get("conditioning")),
        capability=_capability_defaults(cap),
        parameters=ParameterSchema(native_api=native_api,
                                   native_api_source=native_source,
                                   search_bounds=_domains(cap.allowed_params, cap.integer_params),
                                   integer_params=frozenset(cap.integer_params),
                                   start_values=FrozenMap(start_values)),
        budget=BudgetPolicy(formula=adapter.budget_formula, parameters=tuple(adapter.budget_parameters),
                            defaults=FrozenMap(adapter.budget_defaults), cap=adapter.eval_budget_cap,
                            default_budget=adapter.estimate_budget({})),
        resources=ResourcePolicy(reference_runtime_s=None, hard_ceiling_s=hard,
                                 hard_ceiling_source="adapter:hard_ceiling_seconds"),
        progress=ProgressPolicy(adapter.incremental_parse_interval_seconds, "hard_ceiling"),
        outputs=OutputContract(outputs_diagnostic_only=cap.outputs_diagnostic_only,
                               evidence_kind=adapter.evidence_kind,
                               advisory_score_prefix=adapter.advisory_score_prefix or None,
                               advisory_score_directions=FrozenMap(adapter.advisory_score_directions),
                               **_emission_fields(getattr(adapter, "emission_ordinal", None))),
        card=card, legacy_capability=cap,
    )


@dataclass(frozen=True)
class MethodRegistry:
    """Read-only lookup of every discovered method (frozen for one resolution)."""
    specs: FrozenMap            # family -> MethodSpec (built-ins, then plugins in discovery order)
    observations: FrozenMap     # protocol id -> MethodSpec(role="observation")
    cards: tuple                # every packaged MethodCard, packaged order
    legacy_aliases: FrozenMap   # family -> NativeMethod provider alias string
    discovery_inputs: FrozenMap
    _capabilities: Any = field(default=None, compare=False, repr=False, hash=False)

    @classmethod
    def discover(cls, *, runtime_bucket_id: str = "rb_default",
                 unavailable: tuple[str, ...] = ()) -> "MethodRegistry":
        from .. import capability_registry as registry
        from ..backend_extensions import backend_adapter_origins, load_backend_adapters
        from .catalog import LEGACY_PROVIDERS
        builtins = registry.builtin_capabilities(runtime_bucket_id=runtime_bucket_id,
                                                 unavailable=unavailable)
        adapters = load_backend_adapters()
        origins = backend_adapter_origins()
        for family in adapters:
            if family in builtins:
                raise MethodCollisionError(
                    f"backend extension {family!r} collides with a built-in family "
                    f"(provider {origins.get(family, 'unrecorded')})")
        for family, provider in LEGACY_PROVIDERS.items():
            if family in builtins:
                raise MethodCollisionError(f"legacy alias {family!r} ({provider}) collides with a built-in family")
        merged = registry.apply_plugin_search_profile(registry.merge_extension_capabilities(builtins, adapters))
        cards = method_card_catalog()
        by_family = {card.family: card for card in cards}
        specs = {}
        for family, cap in merged.items():
            if family in builtins:
                specs[family] = _builtin_spec(family, cap, by_family.get(family))
            else:
                specs[family] = _plugin_spec(family, adapters[family], cap,
                                             origins.get(family, "unrecorded"), by_family.get(family),
                                             LEGACY_PROVIDERS)
        observations = _observation_specs()
        clash = set(observations) & set(specs)
        if clash:
            raise MethodCollisionError(f"observation protocol IDs collide with methods: {sorted(clash)}")
        return cls(specs=FrozenMap(specs), observations=FrozenMap(observations), cards=cards,
                   legacy_aliases=FrozenMap(LEGACY_PROVIDERS),
                   discovery_inputs=FrozenMap({k: os.environ.get(k) for k in DISCOVERY_ENVIRONMENT}),
                   _capabilities=merged)

    def get(self, family: str) -> MethodSpec | None:
        return self.specs.get(family)

    def card(self, family: str) -> MethodCard | None:
        return next((card for card in self.cards if card.family == family), None)

    def known(self, family: str) -> bool:
        """Discovered, a provider alias name, or described by a packaged card."""
        return (family in self.specs or family in self.legacy_aliases
                or family in self.observations or self.card(family) is not None)

    def require(self, family: str) -> MethodSpec:
        spec = self.specs.get(family) or self.observations.get(family)
        if spec is not None:
            return spec
        if family in self.legacy_aliases:
            raise UnknownMethodError(f"method {family!r} is a legacy alias ({self.legacy_aliases[family]}) "
                                     "that is not loaded; register it through trex.backends")
        raise UnknownMethodError(f"unknown method family {family!r}")

    def capability_registry(self):
        """Compatibility ``CapabilityRegistry`` with the exact merged Capability objects."""
        from ..capability_registry import CapabilityRegistry
        return CapabilityRegistry(capabilities=dict(self._capabilities))

    @property
    def fingerprint(self) -> str:
        return canonical_digest({"specs": {k: v.fingerprint for k, v in self.specs.items()},
                                 "observations": {k: v.fingerprint for k, v in self.observations.items()},
                                 "cards": [card.card_sha256 for card in self.cards],
                                 "legacy_aliases": self.legacy_aliases})


__all__ = ["MethodRegistry", "method_card_catalog", "observation_specs"]
