"""Frozen advisory observation protocols and their qualification gate.

A specification names the execution contract. Runtime inputs, attempt caps and
registered adapters determine executability. Optional certification additionally
verifies a qualification receipt against the exact source, target and evaluator.
Developer runs retain those execution checks and report ``qualified=False``;
absence of certification alone does not make a configured protocol unavailable.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from ..af2_observation import file_sha256
from ..identity import digest

BUNDLE_RESOURCE = "data/config/trex/observation_protocols_v2.json"
QUALIFICATION_SCHEMA = "trex.observation-qualification.v1"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ADAPTERS = {
    "observation_af2": "trex.observations.backends:af2_observation",
    "observation_esmfold2_r": "trex.observations.backends:esmfold2_r_observation",
    "observation_boltz2": "trex.observations.boltz2:boltz2_observation",
    "observation_protenix": "trex.observations.protenix:protenix_observation",
}
COMMON_SOURCES = ("trex/observations/__init__.py", "trex/observations/protocols.py", "trex/observations/identity.py",
                  "trex/observations/ledger.py", "trex/observations/requests.py", "trex/observations/ingest.py",
                  "trex/observations/structure.py", "trex/observations/backends.py")
DEFAULT_SOURCES = {
    "boltz2_complex_prediction": COMMON_SOURCES + (
        "trex/observations/boltz2.py", "trex/observations/boltz2_worker.py", "trex/observations/r_pose.py"),
    "mouse_af2_refold": COMMON_SOURCES + (
        "trex/observations/mouse.py", "trex/af2_refilter_runner.py", "trex/af2_observation.py", "trex/af2_protocol.py",
        "trex/af2_chain_identity.py", "trex/campaign_profiles.py", "trex/backends/af2.py"),
    "esmfold2_complex_prediction": COMMON_SOURCES + (
        "trex/observations/r_pose.py", "plugins/trex-esmfold2-r/src/trex_esmfold2_r/__init__.py",
        "plugins/trex-esmfold2-r/src/trex_esmfold2_r/adapter.py", "plugins/trex-esmfold2-r/src/trex_esmfold2_r/native.py",
        "plugins/trex-esmfold2-r/src/trex_esmfold2_r/esmfold2_r_multichain.json",
        "plugins/trex-esmfold2/src/trex_esmfold2/constants.py", "plugins/trex-esmfold2/src/trex_esmfold2/adapter.py"),
    "proton_energy_decomposition": COMMON_SOURCES + (
        "trex/observations/linkage.py", "trex/proton/scores.py", "trex/proton/adapter.py", "trex/proton/runner.py"),
}
DEFAULT_SOURCES["protenix_complex_prediction"] = COMMON_SOURCES + (
    "trex/observations/protenix.py", "trex/observations/protenix_worker.py", "trex/observations/r_pose.py")
DEFAULT_SOURCES["protenix_target_comparison"] = DEFAULT_SOURCES["protenix_complex_prediction"] + (
    "trex/observations/target_panel.py", "trex/observations/evaluation.py",
    "trex/execution/failure_evidence.py", "trex/output_parsers/native_ledger.py")


class ProtocolUnavailable(ValueError):
    """A protocol is unknown, unqualified or not executable now (typed reason in ``code``)."""

    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


@lru_cache(maxsize=1)
def _bundle_text() -> str:
    return files("trex").joinpath(BUNDLE_RESOURCE).read_text()


def bundle() -> dict:
    value = json.loads(_bundle_text())
    if value.get("schema") != "trex.observation-protocols.v1":
        raise ValueError("Unknown observation protocol bundle schema")
    return value


def registered() -> set[str]:
    """Advisory protocols registered in the method registry (role=observation, lane=optional).

    The bundle above is the data; ``trex.methods.registry`` is the one metadata
    registry, so allowlist, freeze and capability
    snapshot cover exactly these IDs.
    """
    from ..methods.observation_specs import observation_specs
    return {pid for pid, spec in observation_specs().items() if spec.lane == "optional"}


def spec(protocol_id: str) -> dict:
    protocols = bundle()["protocols"]
    if protocol_id not in protocols:
        raise ProtocolUnavailable("observation_protocol_unknown", f"Unregistered observation protocol: {protocol_id}")
    return protocols[protocol_id]


def spec_sha256(protocol_id: str) -> str:
    return digest({"protocol_id": protocol_id, "spec": spec(protocol_id)})


def r_pose_profile(profile_id: str) -> dict:
    profiles = bundle()["r_pose_profiles"]
    if profile_id not in profiles:
        raise ValueError(f"Unknown R pose profile: {profile_id}")
    return profiles[profile_id]


def geometry_definition(profile_id=None) -> dict:
    geometry = bundle()["geometry"]
    value = {"id": geometry["flags_definition_id"], **geometry["flags_definition"]}
    if profile_id == 'structural_geometry_rules_v1':
        value = {**value, 'id': 'structural_geometry_flags_v2', 'missing_region': None,
                 'contact_basis': 'Existing common heavy-atom contact proxy; unchanged cutoff',
                 'clefts': 'configured hotspot set only; no assumed symmetry',
                 'symmetry_images': False,
                 'full_context': 'campaign.target.geometry; unprovided or unresolved regions remain unknown'}
    return value


def geometry_rule_profile(profile_id: str) -> dict:
    profiles = bundle()["geometry"]["rule_profiles"]
    if profile_id == 'structural_geometry_rules_v1':
        source = profiles['c3_homotrimer_geometry_rules_v1']
        return {'id': profile_id, **source,
                'meaning': 'Geometry diagnostics only; no hotspot, full-context or distance-based admission gate.'}
    if profile_id not in profiles:
        raise ValueError(f"Unknown geometry rule profile: {profile_id}")
    return {"id": profile_id, **profiles[profile_id]}


def _config_identity(config):
    if not isinstance(config, dict):
        return config
    result = dict(config)
    return result


def goal_only(protocol_id: str, config: dict) -> bool:
    """Existing endpoint-specific observations; generic cross-predictors remain common."""
    return (config.get('kind') in {'mouse_refold', 'energy_decomposition'}
            or 'target_panel' in config
            or (protocol_id in registered() and spec(protocol_id).get('target_input') == 'protocol.target_panel'))


def selected_for_goals(protocol_id: str, config: dict, *, goals, groups, methods) -> bool:
    """Prepare only authored goal observations; template inventory is not a selection."""
    if not goal_only(protocol_id, config):
        return True
    if not goals:
        return False
    from ..campaign.goals import goal_tools
    tools = goal_tools(goals)
    if tools is not None:
        return protocol_id in tools
    return {'mouse_refold': 'mouse_conservation' in groups,
            'energy_decomposition': 'proton_pottsmpnn_redesign' in methods}.get(config.get('kind'), False)


def configured(adapter) -> dict:
    source = (getattr(adapter, "config", None) or {}).get("campaign", {}).get("observation_protocols", {}) or {}
    result = {}
    for supplied, config in source.items():
        protocol_id = (supplied)
        config = _config_identity(config)
        if goal_only(protocol_id, config):
            from ..campaign.goals import configured as configured_goal, goal_tools
            goal = configured_goal(getattr(getattr(adapter, 'target', None), 'target_id', None)) or {}
            goals = goal.get('secondary_goals') or []
            if not goals:
                continue
            tools = goal_tools(goals)
            if tools is not None and protocol_id not in tools:
                continue
        if protocol_id in result and result[protocol_id] != config:
            raise ValueError(f"Conflicting observation aliases for {protocol_id}")
        result[protocol_id] = config
    return result


def source_hashes(paths) -> dict:
    out = {}
    for relative in paths:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or path.parts[0] not in {"trex", "plugins"}:
            raise ValueError("Qualification source paths are repository-relative trex/ or plugins/ files")
        out[relative] = file_sha256(REPOSITORY_ROOT / path)
    return out


def verify_qualification(adapter, protocol_id: str, config: dict) -> dict:
    """Return the verified receipt; raise ValueError on any drift."""
    config = _config_identity(config)
    path = config.get("qualification_receipt")
    if not path:
        raise ValueError("no qualification receipt configured")
    path = Path(path)
    if file_sha256(path) != config.get("qualification_sha256"):
        raise ValueError("qualification receipt changed")
    receipt = json.loads(path.read_text())
    expected = {"schema": QUALIFICATION_SCHEMA, "protocol_id": protocol_id, "kind": spec(protocol_id)["kind"],
                "protocol_spec_sha256": spec_sha256(protocol_id),
                "target_profile_sha256": digest(adapter.target_profile),
                "evaluator_profile_sha256": digest(adapter.evaluator)}
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"qualification {key} mismatch")
    if receipt.get("status") not in {"qualified", "qualification_only", "unqualified"}:
        raise ValueError("unknown qualification status")
    if not str(receipt.get("reviewer", "")).strip() or not str(receipt.get("rationale", "")).strip():
        raise ValueError("qualification needs reviewer and rationale")
    sources = receipt.get("source_files")
    if receipt.get("source_closure") is not None:
        from ..qualification import receipts as _receipts
        try:
            _receipts.verify_closure(receipt, sources_key="source_files", repo_root=REPOSITORY_ROOT)
        except ValueError:
            raise ValueError("observation source differs from qualification") from None
    if not isinstance(sources, dict) or not sources or source_hashes(sources) != sources:
        raise ValueError("observation source differs from qualification")
    for runtime_path, sha in (receipt.get("runtime_files") or {}).items():
        if file_sha256(Path(runtime_path)) != sha:
            raise ValueError("observation runtime differs from qualification")
    return receipt


def attempt_cap_s(adapter, protocol_id: str, config: dict):
    rule = spec(protocol_id).get("attempts", {}).get("attempt_cap_s")
    if rule == "campaign_L_attempt_cap_s":
        value = adapter.config.get("canonical_evaluation_attempt_cap_s")
    elif spec(protocol_id).get("execution_family") is None:
        return 0.0
    else:
        value = config.get("attempt_cap_s")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def package_files(protocol_id: str, config: dict) -> dict:
    """Verified target-package paths for a protocol with a frozen package."""
    if spec(protocol_id).get('target_input') == 'campaign.target.mouse':
        from .mouse import verify_configured_target
        binding = config.get('target_binding')
        if not binding:
            raise ValueError('Common mouse observation requires the prepared target.mouse binding')
        verify_configured_target(binding)
        return {key: Path(ref['path']) for key, ref in binding['files'].items()}
    if spec(protocol_id).get('target_input') == 'protocol.target_panel':
        from .target_panel import validate_panel
        panel = validate_panel(config.get('target_panel'))
        return {state['id']: Path(state['source']['path']) for state in panel['states']}
    expected = spec(protocol_id).get("package", {}).get("files", {})
    root = config.get("package_root")
    if expected and not root:
        raise ValueError("target package root is not configured")
    out = {}
    for relative, sha in expected.items():
        path = Path(root) / relative
        if not path.is_file() or file_sha256(path) != sha:
            raise ValueError(f"target package file differs: {relative}")
        out[relative] = path
    return out


def _adapter_registered(family) -> bool:
    from ..backend_extensions import get_backend_adapter
    try:
        return get_backend_adapter(family) is not None
    except (ImportError, ValueError, TypeError):
        return False


def execution_adapter_problem(family) -> str | None:
    """Typed reason when an observation execution family has no registered worker adapter, else None."""
    if family and not _adapter_registered(family):
        return f"execution_adapter_not_registered: TREX_BACKEND_PLUGINS lacks {EXECUTION_ADAPTERS[family]}"
    return None


def runtime_problems(adapter, protocol_id: str, config: dict) -> list[str]:
    config = _config_identity(config)
    s = spec(protocol_id)
    problems = []
    if s.get("chain_policy") == "prepared_chain_identity_v1" and config.get("r_pose_policy"):
        problems.append("target_specific_pose_support_policy_not_transferred")
    wanted = s.get("campaign_observation_profile")
    from ..campaign_profiles import observation_scope_matches
    if wanted and not observation_scope_matches(
            wanted, getattr(adapter, "observation_profile", "canonical_af2_target_aligned")):
        problems.append(f"campaign_observation_profile_is_not_{wanted}")
    try:
        package_files(protocol_id, config)
    except (OSError, ValueError) as exc:
        problems.append(f"target_package: {exc}")
    if attempt_cap_s(adapter, protocol_id, config) is None:
        problems.append("attempt_cap_s_not_configured")
    adapter_problem = execution_adapter_problem(s.get("execution_family"))
    if adapter_problem:
        problems.append(adapter_problem)
    return problems


def entry(adapter, protocol_id: str, config: dict) -> dict:
    """Context view of one configured protocol (qualification + executability)."""
    config = _config_identity(config)
    if config.get("kind") == "af2_refold" and protocol_id not in registered():
        qualified = config.get("qualified") is True
        not_requested = config.get("qualification_status") == "not_requested"
        executable = (qualified or not_requested) and config.get("executable") is not False
        out = {**config, "registered": True, "role": "canonical_primary_L",
               "qualified": qualified, "executable": executable,
               "qualification_status": ("qualified" if qualified else
                                         "not_requested" if not_requested else "unqualified"),
               "unavailable_reason": (None if executable else
                                      config.get("unavailable_reason") or "canonical_profile_not_executable")}
        if protocol_id != (getattr(adapter, "observation_profile", "canonical_af2_target_aligned")):
            out.update(qualified=False, executable=False, unavailable_reason="not_the_campaign_canonical_profile")
        return out
    if protocol_id not in registered():
        return {"kind": config.get("kind"), "registered": False, "qualified": False, "executable": False,
                "unavailable_reason": "unregistered_protocol"}
    s = spec(protocol_id)
    out = {"kind": s["kind"], "registered": True, "role": s["role"], "lane": "optional",
           "protocol_spec_sha256": spec_sha256(protocol_id),
           "execution": s.get("execution_family") or "controller_cpu_receipt_read", "qualified": False,
           "executable": False, "strict_or_SU": False, "experimental_endpoints": "unmeasured",
           "unavailable_reason": None}
    if config.get("kind") not in (None, s["kind"]):
        out["unavailable_reason"] = "configured_kind_differs_from_frozen_spec"
        return out
    from ..qualification.policy import required
    if required(adapter.config):
        try:
            receipt = verify_qualification(adapter, protocol_id, config)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            out["unavailable_reason"] = f"unqualified: {exc}"
            return out
        allowed = receipt["status"] == "qualified" or (
            receipt["status"] == "qualification_only" and adapter.config.get("mode") == "adaptive_qualification")
        out.update(qualification_status=receipt["status"], qualification_sha256=config["qualification_sha256"])
        if not allowed:
            out["unavailable_reason"] = f"qualification_status={receipt['status']}"
            return out
        out["qualified"] = True
    else:
        receipt = config.get("execution_contract", {})
        out.update(qualification_status="not_requested", qualification_sha256=None)
    problems = runtime_problems(adapter, protocol_id, config)
    # Verify the hash-bound predictor runtime here, in the snapshot view and outside the
    # ledger lock; admission inside the lock then re-reads no unchanged multi-GB file.
    runtime_files = (receipt.get("predictor_runtime") or {}).get("files")
    if isinstance(runtime_files, dict) and runtime_files:
        from .backends import verify_runtime_files
        try:
            verify_runtime_files(runtime_files, "Predictor")
        except (OSError, ValueError) as exc:
            problems.append(f"predictor_runtime: {exc}"[:300])
    if not required(adapter.config) and s["kind"] == "complex_prediction":
        try:
            contract = runtime_contract(protocol_id, config)
            if s.get('target_input') == 'protocol.target_panel':
                from .target_panel import freeze
                from .identity import r_sequence_input
                from .requests import _r_sample_plan
                panel = config['target_panel']
                positive = next(p for p in panel['states'] if p['id'] == panel['reference_state'])
                sequence_input, _ = r_sequence_input([c for c, _ in positive['chains']],
                                                     [v for _, v in positive['chains']], 'A')
                freeze(panel, sequence_input, contract['predictor_runtime'], _r_sample_plan(s, config)[1])
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
            problems.append(f"predictor_runtime: {exc}"[:300])
    out.update(executable=not problems, unavailable_reason="; ".join(problems) or None,
               attempt_cap_s=attempt_cap_s(adapter, protocol_id, config))
    if s["kind"] == "complex_prediction":
        out["pose_support_default"] = s["R_support_without_qualified_policy"]
        out["pose_policy"] = config.get("r_pose_policy")
        from .requests import _r_sample_plan
        try:
            seeds, models = _r_sample_plan(s, config)
            out.update(sample_seeds=seeds, sample_models=models,
                       predictor_setup=s.get("predictor"),
                       decision_use="Optional: identify uncertainty and how another predictor's result would change the next action. No automatic strict/SU credit; repeated identical inputs reuse the observation.")
        except ValueError as exc:
            out.update(executable=False, unavailable_reason=str(exc))
    return out


def view(adapter) -> dict:
    """All configured protocols with typed qualification/executability (snapshot context)."""
    return {pid: entry(adapter, pid, cfg) for pid, cfg in sorted(configured(adapter).items())}


def execution_available(entry) -> bool:
    """Use explicit executability and qualification from the current protocol view."""
    return entry.get("executable") is True and (
        entry.get("qualified") is True or entry.get("qualification_status") == "not_requested")


def require_executable(adapter, protocol_id: str, kind: str) -> dict:
    """Commit-time re-check (receipts/runtime may drift after the snapshot)."""
    config = configured(adapter).get(protocol_id)
    if config is None:
        raise ProtocolUnavailable("observation_protocol_unknown", f"Protocol {protocol_id} is not configured")
    current = entry(adapter, protocol_id, config)
    if current.get("kind") != kind:
        raise ProtocolUnavailable("observation_unavailable", f"Protocol {protocol_id} is not a {kind} protocol")
    from ..qualification.policy import required
    if required(adapter.config) and current.get("qualified") is not True:
        raise ProtocolUnavailable("observation_unavailable",
                                  f"Protocol {protocol_id} is unqualified: {current.get('unavailable_reason')}")
    if current.get("executable") is not True:
        raise ProtocolUnavailable("observation_unavailable",
                                  f"Protocol {protocol_id} is not executable: {current.get('unavailable_reason')}")
    return {**current, "config": config}


def runtime_contract(protocol_id, config):
    """Execution identity of an advisory predictor, independent of certification.

    Existing receipts may supply runtime paths at prepare; current source and
    assets are bound here. This does not create a qualification receipt.
    """
    config = _config_identity(config)
    if "execution_contract" not in config:
        path = Path(config["qualification_receipt"])
        return json.loads(path.read_text())
    from ..methods import contracts
    contract = dict(config["execution_contract"])
    family = spec(protocol_id).get("execution_family")
    if family == "observation_esmfold2_r":
        from ..methods.adapters import check_runtime
        from ..methods.catalog import load_definition
        definition = load_definition("trex_esmfold2_r.adapter:definition", "esmfold2_r_multichain")
        runtime, assets = check_runtime("esmfold2_r_multichain", require_qualification=False, definition=definition)
        contract["runtime_identity"] = {"asset_digest": assets,
            "environment_sha256": contracts.environment_hash(runtime),
            "plugin_source_sha256": definition.source_hash(), "integration_sha256": contracts.integration_hash(),
            "worker_sha256": contracts.sha256(Path(contracts.__file__).with_name("worker.py"))}
    elif family in {"observation_boltz2", "observation_protenix"}:
        runtime = contract.get("predictor_runtime")
        if not isinstance(runtime, dict) or not runtime.get("files"):
            raise ValueError("Predictor execution contract needs runtime paths and file hashes")
        from .backends import verify_runtime_files
        verify_runtime_files(runtime["files"], "Predictor")
        stem = family.removeprefix("observation_")
        contract["runtime_identity"] = {"asset_digest": digest(runtime["files"]),
            "environment_sha256": digest(runtime),
            "plugin_source_sha256": file_sha256(Path(__file__).with_name(stem + ".py")),
            "integration_sha256": contracts.integration_hash(),
            "worker_sha256": file_sha256(Path(__file__).with_name(stem + "_worker.py"))}
    return contract


def protocol_groups(protocols, *, strict=False):
    "Group current protocol views without rewriting names or unknown facts."
    from copy import deepcopy
    pairs = protocols.items() if isinstance(protocols, dict) else protocols
    groups = {}
    for protocol_id, supplied in pairs:
        row = deepcopy(supplied)
        if strict and isinstance(row, dict) and row.get("protocol_id", protocol_id) != protocol_id:
            raise ValueError(f"Conflicting observation protocol identity: {protocol_id}")
        groups.setdefault(protocol_id, []).append((protocol_id, row))
    for protocol_id, rows in groups.items():
        signatures = {digest(row) for _, row in rows}
        if strict and len(signatures) != 1:
            raise ValueError(f"Conflicting observation protocol states: {protocol_id}")
        if len(signatures) == 1:
            groups[protocol_id] = [rows[0]]
    return groups
