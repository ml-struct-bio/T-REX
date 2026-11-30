"""Explicit reviewed activation for the production campaign controller, never auto-promotion.

The activation is a content-pinned review of actual acceptance receipts. It is
not produced by unit tests or inferred from a successful scheduler exit code.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..af2_observation import file_sha256
from ..identity import digest

PRODUCTION_MODE = "campaign_production"
ADAPTIVE_MODES = frozenset({"adaptive_qualification", PRODUCTION_MODE})


def checked_json(reference):
    path = Path(reference["path"])
    if file_sha256(path) != reference["sha256"]:
        raise ValueError("Production acceptance artifact changed")
    return json.loads(path.read_text())


RUNTIME_SOURCE_PROFILE = "runtime_closure_v2"
NONRUNTIME_DIRS = frozenset({"tests", "docs", "benchmarks", "__pycache__"})


def source_files(root, *, profile=RUNTIME_SOURCE_PROFILE, plugin_packages=None):
    """Pin executable inputs; ``all_sources_v1`` pins every source file for receipts that name it."""
    root = Path(root)
    if profile == "all_sources_v1":
        return {str(p.relative_to(root)): file_sha256(p)
                for folder in ("trex", "plugins") for p in (root / folder).rglob("*")
                if p.is_file() and p.suffix in {".py", ".json", ".yaml", ".yml"}
                and "__pycache__" not in p.parts}
    if profile != RUNTIME_SOURCE_PROFILE:
        raise ValueError("Unknown production runtime source profile")
    if plugin_packages is not None:
        if (not isinstance(plugin_packages, list)
                or any(not isinstance(name, str) or not name or name in {".", ".."}
                       or "/" in name or "\\" in name for name in plugin_packages)
                or len(set(plugin_packages)) != len(plugin_packages)):
            raise ValueError("Invalid production plugin package allowlist")
        if any(not (root / "plugins" / name).is_dir() for name in plugin_packages):
            raise ValueError("Missing selected production plugin package")
    roots = [root / "trex"] + ([root / "plugins"] if plugin_packages is None else
                               [root / "plugins" / name for name in plugin_packages])
    selected = {}
    for folder in roots:
        for path in folder.rglob("*"):
            relative = path.relative_to(root)
            # Setuptools distributions are copies of plugin src, not the
            # executable plugin source. A local wheel build must not change the
            # closure compared with a clean Git snapshot. Scope this exclusion
            # to package-root outputs, not arbitrary native dirs named build.
            if (len(relative.parts) > 2 and relative.parts[0] == "plugins"
                    and relative.parts[2] in {"build", "dist"}):
                continue
            if (path.is_file() and not NONRUNTIME_DIRS.intersection(relative.parts)
                    and path.suffix in {".py", ".json", ".yaml", ".yml", ".toml", ".patch", ".sh"}):
                selected[str(relative)] = file_sha256(path)
    for name in ("pyproject.toml", "uv.lock"):
        if (root / name).is_file():
            selected[name] = file_sha256(root / name)
    return selected


def _capability_problem(family, cap, *, source_profile, packages):
    """None when the method receipt is a qualified source-pinned one; else the reason.

    A receipt naming plugin sources outside the reviewed ``runtime_closure_v2``
    plugin list is a review/configuration error for every lane (raised): an
    optional lane may become unavailable, but production never runs unreviewed code.
    """
    try:
        receipt = checked_json({"path": cap["qualification_receipt"], "sha256": cap["qualification_sha256"]})
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return f"qualification receipt unavailable: {type(exc).__name__}: {exc}"
    if (receipt.get("status") != "qualified" or receipt.get("method_family") != family
            or not receipt.get("native_sources") or not receipt.get("runtime_files")):
        return "Production requires qualified source-pinned method receipts"
    if source_profile == RUNTIME_SOURCE_PROFILE and packages is not None:
        for name in receipt["native_sources"]:
            parts = Path(name).parts
            if len(parts) > 1 and parts[0] == "plugins" and parts[1] not in packages:
                raise ValueError("Capability uses a plugin outside the reviewed runtime closure")
    return None


def _observation_protocol_status(resolved, *, require_qualification=True):
    """Advisory observation protocols are optional lanes, read from the resolver.

    Core (canonical L) protocols are validated by the controller. An unregistered
    non-canonical protocol ID is a configuration error. A registered protocol whose
    receipt is missing, changed or unqualified, or whose declared campaign scope
    differs, is recorded ``unavailable`` (re-verified at runtime) and never fails
    activation.
    """
    out = {}
    for protocol_id, entry in sorted(resolved.observations.items()):
        if entry["lane"] == "core":
            continue
        if entry["state"] != "registered":
            raise ValueError(f"Production observation adapter is not implemented for unregistered protocol {protocol_id}")
        protocol = entry["configured"]
        try:
            if entry["campaign_scope"] not in {"any_bound_campaign", "matches"}:
                raise ValueError(entry["campaign_scope"])
            if not require_qualification:
                out[protocol_id] = {"lane": "optional", "kind": entry["kind"],
                                    "status": "not_requested", "reason": None}
                continue
            receipt = checked_json({"path": protocol["qualification_receipt"], "sha256": protocol["qualification_sha256"]})
            if receipt.get("status") != "qualified" or receipt.get("protocol_id") != protocol_id:
                raise ValueError(f"qualification status {receipt.get('status')!r}")
            out[protocol_id] = {"lane": "optional", "kind": entry["kind"],
                                "status": "receipt_verified_runtime_check_pending", "reason": None}
        except (OSError, KeyError, TypeError, ValueError) as exc:
            out[protocol_id] = {"lane": "optional", "kind": entry["kind"], "status": "unavailable",
                                "reason": f"{type(exc).__name__}: {exc}"}
    return out


ACTIVATION_SCHEMA = "trex.production-activation.v1"
REVIEWED_STATUS = "reviewed_for_bounded_production"
DRAFT_STATUS = "draft"
ACCEPTANCE_KINDS = ("af2_refold", "tranche_restart", "de_novo_feedback")


def validate_activation(config, *, source_root=None):
    """Reviewed activation; core methods must validate, optional lanes never block."""
    return activation_report(config, source_root=source_root)["activation"]


def activation_report(config, *, source_root=None, stage="reviewed"):
    """Activation plus the recorded status of optional lanes (pH redesign, advisory observations).

    Lanes come from the single method resolver (``trex.methods``, MethodSpec.lane):
    it enforces the campaign-profile allowlist, ``launch.enabled_families`` =
    configured methods + evaluator closure, at least one configured and launched
    core method, and the runtime closure of enabled plugins. Core methods must carry
    qualified source-pinned receipts or activation fails. An optional lane whose
    receipt is missing, changed or unqualified is recorded ``unavailable`` with its
    reason and does not fail activation (the controller re-verifies it per tick).

    ``stage="draft"`` (``trex prepare``) runs every check on an
    unreviewed ``status=draft`` activation and tolerates absent acceptance
    references (each present one must still verify); it never authorizes a run.
    Only ``stage="reviewed"`` (the default, used by the controller) accepts a run.
    """
    if stage not in {"reviewed", "draft"}:
        raise ValueError("Unknown activation validation stage")
    root = Path(source_root) if source_root else Path(__file__).resolve().parents[2]
    if config.get("mode") != PRODUCTION_MODE:
        raise ValueError("Production activation requires explicit production mode")
    from ..qualification.policy import required
    certified = required(config)
    activation = checked_json(config["production_activation"])
    expected_status = REVIEWED_STATUS if stage == "reviewed" else DRAFT_STATUS
    if not certified:
        expected_status = "prepared_unverified"
    if activation.get("schema") != ACTIVATION_SCHEMA or activation.get("status") != expected_status:
        raise ValueError("Missing reviewed production activation" if stage == "reviewed"
                         else "Draft validation requires an unreviewed draft activation")
    for key in ("total_gpu_h", "canonical_evaluation_attempt_cap_s"):
        value = config.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Finite positive production resource ceilings required")
    body = {k: v for k, v in config.items() if k != "production_activation"}
    if activation.get("config_sha256") != digest(body):
        raise ValueError("Production configuration differs from reviewed activation")
    source_profile = activation.get("runtime_source_profile", "all_sources_v1")
    packages = activation.get("runtime_plugin_packages")
    actual = source_files(root, profile=source_profile, plugin_packages=packages)
    if not actual or activation.get("source_files") != actual:
        raise ValueError("Production source differs from reviewed activation")
    if "plan_sha256" in activation:
        raise ValueError("This activation was prepared by an earlier release that bound a plan document; "
                         "prepare the run again")
    launch = activation.get("launch", {})
    workers = launch.get("worker_gpus", [])
    if (not workers or not all(isinstance(g, str) and g.strip() for g in workers)
            or len(workers) != len(set(workers))):
        raise ValueError("Explicit unique production worker allocation required")
    wall = launch.get("max_wall_h")
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0:
        raise ValueError("Finite production wall limit required")
    if not launch.get("llm_model") or not isinstance(launch.get("enabled_families"), list):
        raise ValueError("Explicit production model and family selection required")
    campaign = config.get("campaign", {})
    if campaign.get("qualification_task") or config.get("fixed_wave"):
        raise ValueError("Production cannot inherit qualification instructions or fixed actions")
    caps = campaign.get("capabilities", {})
    if not caps:
        raise ValueError("No production method capability")
    resolved = resolved_methods(config, activation)
    optional = {}
    for family, method in resolved.configured():
        problem = (_capability_problem(family, caps[family], source_profile=source_profile, packages=packages)
                   if certified else None)
        if method.lane == "optional":
            optional[family] = {"lane": "optional", "status": "unavailable" if problem else ("receipt_verified" if certified else "not_requested"),
                                "reason": problem}
        elif problem:
            raise ValueError(problem)
    acceptance = activation.get("acceptance", {})
    for kind in ACCEPTANCE_KINDS if certified else ():
        if stage == "draft" and kind not in acceptance:
            continue
        receipt = checked_json(acceptance[kind])
        from .acceptance_scope import validate as validate_acceptance
        validate_acceptance(receipt, config, kind, source_root=root)
    # Unsupported optional observations must not be advertised as executable; registered
    # advisory protocols are optional lanes whose executability is re-verified at runtime.
    observations = _observation_protocol_status(resolved, require_qualification=certified)
    for family, status in {**optional, **observations}.items():
        if status["status"] == "unavailable":
            print(f"[production_activation] optional lane {family} unavailable: {status['reason']}", flush=True)
    return {"activation": activation, "optional_lanes": optional, "observation_protocols": observations,
            "core_methods": [family for family, _ in resolved.core_methods()]}


def resolved_methods(config, activation):
    """Static method resolution of a production activation.

    Enforces the campaign-profile allowlist, requires
    ``launch.enabled_families`` to equal the configured methods plus the canonical
    evaluator closure (conflicts are errors, never last-wins), requires a configured
    and launched core-lane method, and keeps every enabled plugin inside the
    reviewed ``runtime_closure_v2`` plugin list. Receipt contents are verified by
    ``activation_report`` and per tick.
    """
    from ..methods.registry import MethodRegistry
    from ..methods.resolve import CampaignMethods, MethodAllowlistError, resolve
    campaign = CampaignMethods.from_tranche_config(config, activation=activation)
    if campaign.allowlist is None:
        raise MethodAllowlistError("Production activation requires a campaign goal profile with a method allowlist")
    return resolve(MethodRegistry.discover(), campaign)


def validate_launch(adapter, args):
    if adapter.config["mode"] != PRODUCTION_MODE:
        return
    activation = validate_activation(adapter.config)
    launch = activation["launch"]
    resolved = resolved_methods(adapter.config, activation)
    actual = {"worker_gpus": [g.strip() for g in args.worker_gpus.split(",") if g.strip()],
              "max_wall_h": args.max_wall_h, "llm_model": args.llm_model,
              "enabled_families": sorted({f.strip() for f in args.enabled_families.split(",") if f.strip()})}
    expected = {**launch, "enabled_families": resolved.enabled_families()}
    if actual != expected:
        raise ValueError("Controller launch differs from reviewed production resources/model/families")
