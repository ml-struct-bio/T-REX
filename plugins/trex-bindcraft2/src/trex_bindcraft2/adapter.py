"""BindCraft2 adapter contract for the T-REX host."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import fields
from pathlib import Path

from trex.backend_extensions import BackendAdapter, BackendCommand
from trex.methods.capability import Capability

from . import BACKEND_REVISION, __version__
from .structures import contained, input_identity, sha256, write_once
from .target_profile import read_profile

FAMILY = "bindcraft2"
MANIFEST = "trex_bindcraft2_launch.json"
# Outer-planner resource guardrails, NOT performance-optimal scientific values.
# They only constrain explicit overrides. Omitted native options stay omitted:
# in particular, there is no default trajectory cap or recycle override.
_METADATA = json.loads(Path(__file__).with_name("method.json").read_text())
PARAMETERS = {name: (spec["min"], spec["max"])
              for name, spec in _METADATA["parameters"].items()}
# Registry-only work proxy: proposals per trajectory, never a campaign total.
# The native CPU probe checks this against the pinned upstream defaults.
DEFAULT_SEQUENCE_CANDIDATES = 10


def runtime_paths() -> tuple[Path, Path, Path]:
    values = []
    for suffix in ("REPO", "PYTHON", "AF2_PARAMS"):
        raw = os.environ.get(f"TREX_BINDCRAFT2_{suffix}", "").strip()
        if not raw or not Path(raw).is_absolute():
            raise ValueError(f"Set absolute TREX_BINDCRAFT2_{suffix}")
        # Keep the venv interpreter symlink: resolving it would escape the venv.
        values.append(Path(raw).absolute() if suffix == "PYTHON" else Path(raw).resolve())
    return tuple(values)


def check_runtime() -> tuple[Path, Path, Path]:
    repo, python, parameters = runtime_paths()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("BindCraft2 interpreter is absent/not executable")
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       text=True, timeout=15).strip()
    if revision != BACKEND_REVISION:
        raise ValueError(f"Unreviewed BindCraft2 revision {revision}; expected {BACKEND_REVISION}")
    # v1.0.4 stamps any porcelain entry, including untracked files, as a dirty CIF revision.
    changed = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"],
                                     text=True, timeout=15).strip()
    if changed:
        raise ValueError(f"Pinned BindCraft2 checkout is not clean: {changed}")
    for name in [f"model_{i}_multimer_v3" for i in range(1, 6)] + ["model_1_ptm", "model_2_ptm"]:
        options = [parameters / f"params_{name}.npz", parameters / "params" / f"params_{name}.npz"]
        if not any(p.is_file() and p.stat().st_size >= 100 * 1024**2 for p in options):
            raise ValueError(f"Missing/incomplete AF2 checkpoint: {name}")
    # The worker uses the neutral variant (BindCraft2's default; worker.py sets BINDCRAFT_MPNN_WEIGHTS).
    mpnn = repo / "bindcraft/weights/proteinmpnn/weights_neutral/v_48_020.npz"
    if not mpnn.is_file() or mpnn.stat().st_size < 1024**2:
        raise ValueError("Missing/incomplete BC2 ProteinMPNN checkpoint")
    return repo, python, parameters


def preflight() -> tuple[bool, str]:
    try:
        repo, python, _ = check_runtime()
        code = ("import sys, importlib.util; "
                "assert sys.version_info >= (3,12); "
                "print(importlib.util.find_spec('bindcraft').origin)")
        origin = subprocess.check_output([str(python), "-I", "-c", code], text=True,
                                         timeout=30).strip()
        if Path(origin).resolve() != repo / "bindcraft/__init__.py":
            raise ValueError("BindCraft2 import escaped pinned checkout")
        return True, "Pinned backend, interpreter and checkpoints found; GPU validation is separate"
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError) as exc:
        return False, str(exc)



def settings_mode():
    mode = os.environ.get("TREX_BINDCRAFT2_SETTINGS_MODE", "inherit")
    if mode not in {"inherit", "adaptive", "locked"}:
        raise ValueError("Unknown BindCraft2 settings mode")
    return mode


def defaults_locked():
    mode = settings_mode()
    return mode == "locked" or (mode == "inherit" and
                                os.environ.get("TREX_OFFICIAL_BINDER_DEFAULTS", "0") == "1")


def _integers(delta: dict) -> dict:
    if defaults_locked():
        allowed = {"target_length_min", "target_length_max", "number_of_final_designs"}
        # Registry requires this budget key; its sole admissible value is native.
        if delta.get("sequence_candidates", DEFAULT_SEQUENCE_CANDIDATES) != DEFAULT_SEQUENCE_CANDIDATES:
            raise ValueError("official_binder_defaults preserves native sequence_candidates")
        if set(delta) - allowed - {"sequence_candidates"}:
            raise ValueError("official_binder_defaults forbids BindCraft2 scientific overrides/attempt caps")
    result = {}
    for key, value in delta.items():
        if key not in PARAMETERS:
            raise ValueError(f"Unknown BindCraft2 parameter: {key}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be an integer")
        integer = _METADATA["parameters"][key]["type"] == "integer"
        if not math.isfinite(value) or (integer and int(value) != value):
            raise ValueError(f"{key} must be a finite integer")
        low, high = PARAMETERS[key]
        if not low <= value <= high:
            raise ValueError(f"{key} outside reviewed range")
        result[key] = int(value) if integer else float(value)
    return result


def _tokens(tokens, identity):
    numbers = {entry["chain"]: set(entry["residue_numbers"]) for entry in identity.get("chains", [identity])}
    result = []
    for token in tokens:
        match = re.fullmatch(r"([A-Za-z0-9])([1-9][0-9]*)", str(token))
        if not match or match[1] not in numbers or int(match[2]) not in numbers[match[1]]:
            raise ValueError(f"Unmapped hotspot/coldspot {token!r}; require explicit author chain+residue")
        if token in result:
            raise ValueError(f"Duplicate site residue: {token}")
        result.append(token)
    return result


def target_details(context) -> dict:
    chains = context.target.chain_ids
    if not 1 <= len(chains) <= 3 or len(set(chains)) != len(chains) or any(not re.fullmatch(r"[A-Za-z0-9]", c) for c in chains):
        raise ValueError("BindCraft2 requires one to three distinct author chains")
    selected = ",".join(chains)
    if context.target_chains_csv and context.target_chains_csv != selected:
        raise ValueError("Launch/target chain selection differs")
    identity = input_identity(context.target_pdb, selected)
    hot = _tokens(context.target.hotspots, identity)
    cold = _tokens(context.target.forbidden_surfaces, identity)
    if set(hot) & set(cold):
        raise ValueError("Hotspots and forbidden surfaces overlap")
    if any(n < 1 or n > 9999 for n in identity["residue_numbers"]):
        raise ValueError("Target author numbering does not fit the canonical PDB route")
    binder = context.binder_chain or next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in chains)
    if not re.fullmatch(r"[A-Za-z0-9]", binder) or binder in chains:
        raise ValueError("Invalid/colliding binder chain")
    options = _integers(dict(context.candidate.config_delta or {}))
    lengths = [options.get("target_length_min", context.length_range[0]),
               options.get("target_length_max", context.length_range[1])]
    from trex.design_contracts import check_requested_lengths
    check_requested_lengths(lengths)
    if any(isinstance(n, bool) or not isinstance(n, int) for n in lengths) or not 25 <= lengths[0] <= lengths[1] <= 250:
        raise ValueError("Ordinary binder length range must satisfy 25 <= min <= max <= 250")
    details = {"identity": identity, "hotspots": hot, "coldspots": cold,
               "binder_chain": binder, "options": options, "lengths": lengths}
    details["profile"] = read_profile(context, details, _tokens)
    return details


def validate_target(context) -> None:
    target_details(context)


def build_command(context):
    if context.candidate.method_family != FAMILY:
        raise ValueError("Wrong candidate method family")
    details = target_details(context)  # Required even on the Claude host.
    repo, python, parameters = check_runtime()
    root = context.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    out = contained(root, root / "results")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty BC2 worker output; automatic resume is disabled")
    out.mkdir(exist_ok=True)
    copied = contained(out, out / ("input_target" + context.target_pdb.suffix.lower()))
    write_once(copied, context.target_pdb.read_bytes())
    identity = details["identity"]
    if type(context.campaign_seed) is not int:
        raise ValueError("Campaign seed must be an integer")
    seed_material = f"{context.target.target_id}:{context.candidate.candidate_id}"
    if context.campaign_seed:
        seed_material = f"{context.campaign_seed}:{seed_material}"
    seed = int.from_bytes(hashlib.sha256(seed_material.encode()).digest()[:4], "big") % (2**31)
    settings = {
        "modality": "binder",
        "targets": [{"name": "target", "target_path": str(copied),
                     "chains": identity["chain"], "hotspots": ",".join(details["hotspots"]),
                     "coldspots": ",".join(details["coldspots"])}],
        "binder_lengths": details["lengths"], "campaign_seed": seed,
        "project_folder": str(out), "save_design_trajectory": True,
        **{key: value for key, value in details["options"].items() if not key.startswith("target_length_")},
    }
    profile = details["profile"]
    if profile is not None:
        profile_snapshot = contained(out, out / "target_profile.json")
        write_once(profile_snapshot, Path(profile["profile_source"]).read_bytes())
        if sha256(profile_snapshot) != profile["profile_sha256"]:
            raise ValueError("Target profile changed during launch preparation")
        settings["targets"] = []
        for state in profile["states"]:
            source = Path(state["target"]["source"])
            snapshot = contained(out, out / ("input_" + state["name"] + source.suffix.lower()))
            write_once(snapshot, source.read_bytes())
            if sha256(snapshot) != state["target"]["sha256"]:
                raise ValueError("Profile input changed during launch preparation")
            state["input_file"] = snapshot.name
            settings["targets"].append({
                "name": state["name"], "target_path": str(snapshot),
                "chains": state["target"]["chain"], "hotspots": ",".join(state["hotspots"]),
                "coldspots": ",".join(state["coldspots"]), "weight": state["weight"],
                "objective": "target",
            })
    # Adaptive mode preserves native false when omitted. Inherit/locked enable
    # forced targeting when every target has authored hotspots.
    if "forced_targeting" in details["options"]:
        settings["forced_targeting"] = bool(details["options"]["forced_targeting"])
    elif settings_mode() != "adaptive" and all(t["hotspots"] for t in settings["targets"]):
        settings["forced_targeting"] = True
    forced_targeting = settings.get("forced_targeting", False)
    settings_path = contained(out, out / "settings.json")
    write_once(settings_path, json.dumps(settings, indent=2, sort_keys=True) + "\n")
    worker = Path(__file__).with_name("worker.py").resolve()
    manifest = {"schema": "trex.bindcraft2.launch.v1", "plugin_version": __version__,
                "backend_revision": BACKEND_REVISION, "backend_repo": str(repo),
                "settings_policy": ("upstream-defaults-locked" if
                    defaults_locked()
                    else "upstream-defaults-with-explicit-action-overrides"),
                "explicit_action_overrides": details["options"],
                "backend_python": str(python), "af2_params": str(parameters),
                "target_id": context.target.target_id, "candidate_id": context.candidate.candidate_id,
                "target": identity, "binder_chain": details["binder_chain"],
                "binding_site_mode": "specified" if details["hotspots"] else "unconstrained",
                "forced_targeting": forced_targeting,
                "settings_mode": settings_mode(),
                "settings_sha256": sha256(settings_path), "worker_sha256": sha256(worker),
                "settings_file": "settings.json", "input_file": copied.name,
                "limitations": ["single-positive-structured-target", "single-chain-binder",
                                "no-automatic-resume", "native-metrics-diagnostic-only"]}
    if profile is not None:
        manifest.update(schema="trex.bindcraft2.launch.v2", target_profile=profile)
        manifest["limitations"] = ["two-positive-structured-targets", "single-chain-binder",
                                  "no-automatic-resume", "native-metrics-diagnostic-only",
                                  "canonical-score-conversion-primary-target-only",
                                  "no-pH-conditioned-model-or-measured-binding"]
    manifest_path = contained(out, out / MANIFEST)
    write_once(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return BackendCommand(argv=(str(python), "-I", str(worker), str(manifest_path)),
                          output_dir=out, cwd=repo,
                          env={"PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1",
                               "PYTHONUNBUFFERED": "1", "JAX_PLATFORMS": "cuda",
                               "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "LD_LIBRARY_PATH": ""})


def create_adapter():
    from .parser import EMISSION_SOURCE, parse_output
    official = defaults_locked()
    parameters = dict(PARAMETERS)
    if official:
        parameters = {k: v for k, v in parameters.items()
                      if k in {"target_length_min", "target_length_max", "number_of_final_designs"}}
        parameters["sequence_candidates"] = (10.0, 10.0)
    capability = Capability(
        family=FAMILY, default_operator_id="bindcraft2_design", default_lane_id=FAMILY,
        default_cost_class="extended", runtime_bucket_id=f"rb_bc2_{BACKEND_REVISION[:8]}_upstream_v2",
        availability="available", preflight=preflight, allowed_params=parameters,
        integer_params=frozenset(k for k in parameters if _METADATA["parameters"][k]["type"] == "integer"),
        role="generator", outputs_diagnostic_only=True,
        notes="Pinned BC2, one structured target or an operator-configured two-target profile; "
              "one to three chains per target, shared binder sequence. Native binder defaults, including "
              "autotune, desperation and memory-aware worker packing, are preserved. Default "
              "stop is one accepted design or the host campaign deadline; no implicit attempt cap. "
              "sequence_candidates is proposals per trajectory, NOT total work or AF2 evaluations; "
              "actual GPU-h is measured by the host. Native scores are "
              "diagnostic only. Canonical structure_refilter evaluates the campaign primary target. "
              "Neither pH-selective binding, cross-reactivity nor affinity is established by native scores. "
              "Explicit loss weights/recycles override upstream defaults only when unlocked. "
              "forced_targeting=0/1 is native false/true; adaptive omission preserves native false. "
              "Helicity weight sign follows the pinned loss: positive favors i,i+3 contact in the "
              "local negative-log-contact term, negative opposes it; whole-protein outcomes require observation."
              + (" Official binder defaults are locked; the outer planner may choose target lengths "
                 "and accepted-design goals, while native autotune/desperation remain enabled."
                 if official else ""),
    )
    kwargs = dict(capability=capability, build_command=build_command, parse_output=parse_output,
                  budget_parameters=("sequence_candidates",),
                  budget_defaults={"sequence_candidates": DEFAULT_SEQUENCE_CANDIDATES},
                  eval_budget_cap=int(PARAMETERS["sequence_candidates"][1]),
                  # Host API requires a finite backstop (maximum seven days).
                  # Normal campaigns stop earlier at their own GPU/wall budget.
                  hard_ceiling_seconds=7 * 24 * 3600)
    supported = {field.name for field in fields(BackendAdapter)}
    if "advisory_score_prefix" in supported:
        kwargs["advisory_score_prefix"] = "bindcraft2_native_"
    if "target_support" in supported:
        kwargs["target_support"] = _METADATA["target_support"]
        kwargs["evidence_kind"] = _METADATA["evidence_kind"]
    if "incremental_parse_interval_seconds" in supported:
        kwargs["incremental_parse_interval_seconds"] = 60.0
    if "emission_ordinal" in supported:
        # Refolded-CSV row order; ranked-only finals keep the host's
        # content-hash fallback (parser: unavailable_content_hash_fallback).
        kwargs["emission_ordinal"] = {"source": EMISSION_SOURCE, "coverage": "finals_with_native_row"}
    # Feature detection, not host monkey-patching: the Claude host has the smaller API.
    if "binding_site_capabilities" in supported:
        from trex.binding_sites import BindingSiteCapabilities
        kwargs.update(binding_site_capabilities=BindingSiteCapabilities(
            supported_modes=("specified", "unconstrained"), supports_forbidden_surfaces=True,
            backend_residue_indexing="pdb_author",
            evidence=f"BC2 {BACKEND_REVISION}; plugin input-translation tests"),
            validate_target=validate_target, expected_runtime_seconds=3600,
            incremental_parse_interval_seconds=60.0,
            advisory_score_prefix="bindcraft2_native_")
    return BackendAdapter(**kwargs)
