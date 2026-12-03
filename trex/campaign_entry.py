"""Production campaign entry point from checked-in configuration.

One documented command path from checked-in configuration to a launchable run::

    trex prepare               checked-in campaign YAML + template + receipt registry
                               + explicit launch parameters -> new run directory with a
                               frozen source snapshot, controller config, DRAFT activation
                               and an sbatch launch script (never submitted here)
    trex approve               explicit reviewer -> reviewed activation after
                               re-validating everything in the frozen source
    trex verify-run            internal: the same validation inside the snapshot env
    trex drain                 POST: drain admitted L before export
    trex drain-status          exit 0 only if the latest drain receipt is drained
    trex readout               CPU accounting of a settled allocation cutoff
    trex campaign profile      print the target/constraint identity receipts must bind
    trex campaign method-receipt  reviewed method qualification receipt from actual evidence

Every gate is reused, never re-implemented: the campaign loader and target-context
loader, ``trex.methods.resolve`` (allowlist, ReceiptVerifier, runtime closure),
``trex.execution.production`` (activation, ``source_files``, capability checks),
``trex.observations.protocols.verify_qualification`` and the ``TrancheController``
start itself. Opted-in campaign YAML supplies run shape and its physical GPU-h
ceiling; provider spend stays explicit. Nothing here grants qualification or approves a run.

Fatal conditions (nothing launchable is written): a missing or invalid launch budget,
a registry receipt whose bytes differ from its declared SHA256, a receipt or evaluator
report for another target, an evaluator preflight from other AF2 runner source, no
receipt-backed core method, an operator-required method that is not receipt-backed.
A complete run lacking only acceptance/provider receipts is written as
``draft_blocked``: ``approve`` refuses it.

The receipt, evaluator-report and approval requirements above apply to ``--certify``
runs. Without ``--certify`` (the default) a method is selected by a valid execution
contract, no evaluator preflight report or acceptance receipt is required, and prepare
also writes the activation as ``prepared_unverified``, so no ``approve`` step follows.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .af2_observation import file_sha256
from .identity import atomic_json, digest

TEMPLATE_SCHEMA = "trex.campaign-template.v1"
REGISTRY_SCHEMA = "trex.receipt-registry.v1"
MANIFEST_SCHEMA = "trex.run-manifest.v1"
REPORT_SCHEMA = "trex.prepare-report.v1"
APPROVAL_SCHEMA = "trex.run-approval.v1"
VERIFICATION_SCHEMA = "trex.run-verification.v1"
DRAIN_SCHEMA = "trex.post-drain.v1"
METHOD_RECEIPT_SCHEMA = "trex.method-qualification.v1"
PROVIDER_RECEIPT_SCHEMA = "trex.claude-provider-qualification.v1"
# There is no built-in run location; prepare requires --runs-root or --run-root, and a
# production run lives directly under its campaign's run.archive_root.
REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,95}")
REVIEWER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@-]{1,127}")
# Run-directory files (relative names) and their roles.
FILES = {
    "manifest": "run_manifest.json", "report": "prepare_report.json",
    "source_manifest": "source_manifest.json", "runtime_closure": "runtime_closure.json",
    "resolved_definition": "resolved_campaign_definition.json",
    "campaign": "campaign.yaml", "installation_profile": "installation.env", "runtime_profile": "runtime.env",
    "target_constraint": "target_constraint.json", "target_profile": "target_profile.json",
    "target_context": "target_context.json", "target_residue_map": "target_residue_map.tsv",
    "methods_runtime": "methods_runtime.json", "controller_config_draft": "controller_config.draft.json",
    "controller_config": "controller_config.json", "activation_draft": "activation.draft.json",
    "activation": "activation.json", "observation_protocols": "observation_protocols.json",
    "proton_config": "proton_config.json", "operational_values": "operational_values.json",
    "resolved_methods": "resolved_methods.json", "launch": "launch.sbatch", "post_drain": "post_drain.sbatch",
    "approval": "approval.json",
    "executables": "runtime_executables.json",
    "final_su": "final_su.json",  # written by `trex drain` once drained, or by `trex readout` (allocation cutoff)
}
# Run-profile variables owned by prepare or by the campaign file (never by an
# installation profile): a profile setting one of these is a configuration error.
PREPARED_ENV = frozenset({
    "TREX_REPO_ROOT", "PYTHONPATH", "TREX_BACKEND_PLUGINS", "TREX_DISABLE_ENTRYPOINT_BACKENDS",
    "TREX_METHODS_RUNTIME", "TREX_CONTROLLER_PYTHON", "TREX_WORKER_GPUS", "TREX_ENABLED_FAMILIES",
    "TREX_LLM_MODEL", "TREX_LLM_PROFILE", "TREX_LLM_TIMEOUT_S", "TREX_LLM_MAX_TOKENS", "TREX_LLM_MAX_RETRIES",
    "TREX_LLM_THINKING", "TREX_LLM_EFFORT", "TREX_LLM_CAPTURE_THINKING", "TREX_LLM_GPU", "TREX_ENABLE_CRITIC",
    "TREX_TARGET_CONTEXT", "TREX_TARGET_CONTEXT_SHA256", "TREX_TARGET_CONTEXT_TARGET_ID", "TREX_POLICY_MODE",
    "TREX_MAX_WALL_H", "TREX_CHARGED_GPUS", "TREX_TASK_CONTROL", "TREX_TASK_CONTROL_SHA256",
    "TREX_PROVIDER_BUDGET_ROOT", "TREX_LLM_AUDIT_DIR", "TREX_COMPLEXA_CONFIG_DIR",
    "TREX_CROSS_CAMPAIGN_MEMORY"})  # Campaign memory.cross_campaign_path only
# Scientific policy knobs are not installation settings. Prepared
# campaigns select policy through their authored configuration.
UNAUTHORED_POLICY_ENV = frozenset({
    "TREX_METHOD_SEARCH_PROFILE", "TREX_FAMILY_CIRCUIT_MIN_GPU_H", "TREX_WARMSTART_FAMILIES",
    # Read directly by the BindCraft2 plugin (two-target design) and the AF2 parser
    # (hotspot fallback); neither is set by the campaign, so a profile value would
    # silently change design or site metrics.
    "TREX_BINDCRAFT2_TARGET_PROFILE", "TREX_AF2_HOTSPOTS",
})
UNAUTHORED_POLICY_PREFIXES = ("TREX_CHAIN_REFILTER_", "TREX_HIGH_COST_")
INHERITED_AUTH_ENV = frozenset({"TREX_CLAUDE_TOKEN_FILE"})
# Installation-profile keys prepare may need for selected methods (checked at launch
# by ``trex design`` preflight; recorded here when missing).
INSTALLATION_HINTS = {
    "structure_refilter": ("TREX_COMPLEXA_PYTHON", "TREX_LEGACY_COMPLEXA_REPO", "TREX_FOLDSEEK_BIN", "TREX_MMSEQS_BIN"),
    "complexa": ("TREX_COMPLEXA_REPO", "TREX_COMPLEXA_PYTHON", "TREX_LEGACY_COMPLEXA_REPO"),
    "bindcraft2": ("TREX_BINDCRAFT2_REPO", "TREX_BINDCRAFT2_PYTHON", "TREX_BINDCRAFT2_AF2_PARAMS"),
    "arcrefine": ("TREX_ARCREFINE_REPO", "TREX_ARCREFINE_PYTHON"),
}


class PrepareError(ValueError):
    """Fatal preparation failure; no launchable run is written."""

    def __init__(self, reasons):
        self.reasons = [reasons] if isinstance(reasons, str) else list(reasons)
        super().__init__("; ".join(self.reasons))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _ref(path: Path) -> dict:
    path = Path(path)
    return {"path": str(path), "sha256": file_sha256(path)}


def _checked_ref(value, label: str) -> dict:
    """A ``{path, sha256}`` reference whose bytes match; mismatch is fatal (integrity)."""
    from .identity import require_digest
    if not isinstance(value, dict) or set(value) - {"path", "sha256", "config"} or not {"path", "sha256"} <= set(value):
        raise PrepareError(f"{label}: expected {{path, sha256}}")
    try:
        require_digest(value["sha256"])
    except ValueError as exc:
        raise PrepareError(f"{label}: {exc}") from None
    path = Path(value["path"])
    if not path.is_absolute():
        raise PrepareError(f"{label}: receipt paths must be absolute: {path}")
    if not path.is_file():
        raise PrepareError(f"{label}: receipt file missing: {path}")
    if file_sha256(path) != value["sha256"]:
        raise PrepareError(f"{label}: SHA256 mismatch for {path} (receipt changed after registration)")
    return {"path": str(path), "sha256": value["sha256"]}


def _json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def _number(value, label, *, positive=True):
    if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value) or (
            positive and value <= 0):
        raise PrepareError(f"{label} must be a finite positive number")
    return float(value)


def _integer(value, label, *, minimum):
    if isinstance(value, bool) or type(value) is not int or value < minimum:
        raise PrepareError(f"{label} must be an integer >= {minimum}")
    return value


def _decision_value(entry):
    return entry["value"] if isinstance(entry, dict) and "value" in entry else entry


# ---------------------------------------------------------------------------
# Checked-in definition (campaign YAML + template)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Definition:
    yaml_path: Path
    yaml_sha256: str
    raw: dict
    campaign: Any                 # trex.campaign.models.CampaignConfig
    template_path: Path
    template_sha256: str
    template: dict
    constraint_path: Path
    constraint: Any               # TargetConstraint
    target_pdb: Path
    residue_map: Path
    package_root: Path
    context_path: Path

    @property
    def methods(self) -> dict:
        return self.template["methods"]


def load_definition(config_path: Path) -> Definition:
    """Parse the checked-in YAML and template; check the decision table against both."""
    import yaml
    from .campaign.config import ConfigError, parse_campaign
    from .schemas import TargetConstraint
    yaml_path = Path(config_path).expanduser().resolve()
    # A campaign.yaml ``variant`` switch selects SU-only or target goals; the selected
    # definition is materialized beside the YAML (content-addressed) and read from here on.
    from .campaign.variants import check_claim_goal_ids, materialize
    try:
        check_claim_goal_ids(yaml_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PrepareError(f"target context: {exc}") from None
    try:
        yaml_path = materialize(yaml_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PrepareError(f"campaign variant: {exc}") from None
    try:
        yaml_bytes = yaml_path.read_bytes()
        campaign = parse_campaign(yaml_path, _source_content=yaml_bytes)
    except ConfigError as exc:
        raise PrepareError(f"campaign config: {exc}") from None
    raw = yaml.safe_load(yaml_bytes)
    if campaign.llm.profile is None:
        raise PrepareError("Prepared campaigns require an explicit llm.profile")
    template_path = (yaml_path.parent / campaign.execution.tranche_config_path).resolve()
    try:
        template_bytes = template_path.read_bytes()
        template = json.loads(template_bytes)
    except (OSError, ValueError) as exc:
        raise PrepareError(f"campaign template {template_path}: {exc}") from None
    from .campaign.structural_definition import SCHEMA as STRUCTURAL_TEMPLATE_SCHEMA
    from .document_formats import document_schema
    if document_schema(template) == document_schema({"schema": STRUCTURAL_TEMPLATE_SCHEMA}):
        from .campaign.structural_definition import load_definition as load_structural_definition
        from dataclasses import replace
        return replace(load_structural_definition(yaml_path, raw, campaign, template_path, template),
                       yaml_sha256=hashlib.sha256(yaml_bytes).hexdigest(),
                       template_sha256=hashlib.sha256(template_bytes).hexdigest())
    if campaign.target.ph or campaign.execution.proton_design is not None:
        raise PrepareError('target.ph and execution.proton_design require the common structural template '
                           '(examples/publication_campaign/common.template.json); historical target templates '
                           'retain their explicit solver profiles')
    if template.get("schema") != TEMPLATE_SCHEMA:
        raise PrepareError(f"{template_path} is not a {TEMPLATE_SCHEMA} template")
    if template.get("campaign_config") != yaml_path.name:
        raise PrepareError("Template names a different campaign file")
    from .campaign.definition_resolution import resolve_template
    try:
        template = resolve_template(template, campaign)
    except (ValueError, KeyError, TypeError) as exc:
        raise PrepareError(f"campaign configuration resolution: {exc}") from None
    problems = []
    execution = campaign.execution
    for key, value in template["decisions"]["execution_settings"]["values"].items():
        if getattr(execution, key) != value:
            problems.append(f"execution_settings {key}: campaign file {getattr(execution, key)!r} != template {value!r}")
    decisions = template["decisions"]
    # A superseding decision entry (`binder_length_policy_revision` over `binder_length_policy` for lengths,
    # `llm_profile_revision` over `llm_profile`
    # for the LLM profile) is the one checked when the template has it.
    length_id = "binder_length_policy_revision" if "binder_length_policy_revision" in decisions else "binder_length_policy"
    lengths = decisions[length_id]["values"]
    if (list(execution.binder_length_limits or []) != lengths["binder_length_limits"]
            or execution.binder_length_request != lengths["binder_length_request"]):
        problems.append(f"{length_id} length domains differ between campaign file and template")
    llm_id = "llm_profile_revision" if "llm_profile_revision" in decisions else "llm_profile"
    serves_local_model = str(campaign.llm.model).startswith("vllm/")
    # Claude CLI: no local GPU. Local model: the reserved GPU must be
    # exactly the one llm.server serves on, so the manifest and the campaign file cannot disagree.
    llm_gpu_ok = (campaign.run.llm_gpu is not None and campaign.run.llm_gpu == (campaign.llm.server or {}).get("gpu")
                  if serves_local_model else campaign.run.llm_gpu is None)
    if (campaign.llm.profile != decisions[llm_id]["values"]["profile"]
            or template["llm"]["profile"] != campaign.llm.profile or not llm_gpu_ok):
        problems.append(f"{llm_id}: campaign file must select the template LLM profile with "
                        + ("llm_gpu equal to llm.server.gpu" if serves_local_model else "llm_gpu null"))
    for key, value in (decisions.get("complexa_mcts_initial_default", {}).get("values") or {}).items():
        if getattr(execution, key) != value:
            problems.append(f"complexa_mcts_initial_default {key}: campaign file {getattr(execution, key)!r} != template {value!r}")
    # Template decision `sequence_only_hotspots`: the per-site anchor of sequence-only families.
    for key, value in (decisions.get("sequence_only_hotspots", {}).get("values") or {}).items():
        if getattr(execution, key) != value:
            problems.append(f"sequence_only_hotspots {key}: campaign file {getattr(execution, key)!r} != template {value!r}")
        if key == "sequence_only_hotspots" and any(t not in decisions["target_site"]["values"]["hotspots"] for t in value):
            problems.append("sequence_only_hotspots must be among the target_site hotspots")
    if campaign.policy.critic:
        problems.append("Campaigns run without a Critic; set policy.critic=false")
    constraint_path = (yaml_path.parent / str(raw["target"]["constraint"])).resolve()
    constraint = TargetConstraint(**_json(constraint_path))
    d2 = template["decisions"]["target_site"]["values"]
    if (constraint.target_id != d2["site_profile"] or constraint.chain_ids != d2["chain_ids"]
            or constraint.hotspots != d2["hotspots"] or template["target"]["site_profile"] != d2["site_profile"]):
        problems.append("target_site: target constraint differs from the declared site profile")
    if campaign.target.constraint is None or campaign.target.constraint != constraint_path:
        problems.append("Campaign target constraint differs from the template constraint")
    families = set(campaign.run.enabled_families) - {"structure_refilter"}
    if families != set(template["methods"]):
        problems.append(f"Campaign run.enabled_families {sorted(families)} != template methods {sorted(template['methods'])}")
    from .methods.resolve import CAMPAIGN_ALLOWLISTS
    outside = sorted(set(template["methods"]) - CAMPAIGN_ALLOWLISTS[execution.campaign_goal_profile])
    if outside:
        problems.append(f"Template methods outside the {execution.campaign_goal_profile} allowlist: {outside}")
    package_root = Path(template["target"]["package_root"]).resolve()
    target_pdb = (package_root / template["target"]["structure"]["path"]).resolve()
    if campaign.target.pdb is None or campaign.target.pdb.resolve() != target_pdb:
        problems.append("Campaign target.pdb is not the template target package structure")
    context_path = (template_path.parent / template["context"]["path"]).resolve()
    if campaign.memory.target_context_path is None or campaign.memory.target_context_path.resolve() != context_path:
        problems.append("Campaign target context differs from the template context")
    if problems:
        raise PrepareError(problems)
    return Definition(yaml_path=yaml_path, yaml_sha256=hashlib.sha256(yaml_bytes).hexdigest(), raw=raw, campaign=campaign,
                      template_path=template_path, template_sha256=hashlib.sha256(template_bytes).hexdigest(), template=template,
                      constraint_path=constraint_path, constraint=constraint, target_pdb=target_pdb,
                      residue_map=(package_root / template["target"]["residue_map"]["path"]).resolve(),
                      package_root=package_root, context_path=context_path)


def check_target(defn: Definition) -> dict:
    """Target identity: structure/map hashes, chains, hotspots and the reviewed context (fatal)."""
    from .methods.contracts import target_identity, translate_hotspots
    from .target_context import environment_for_context, load_context
    from .targets import ResolvedTarget
    expected = defn.template["target"]
    problems = []
    for key, path in (("structure", defn.target_pdb), ("residue_map", defn.residue_map)):
        if not path.is_file() or file_sha256(path) != expected[key]["sha256"]:
            problems.append(f"wrong target: {path} does not have the frozen {key} SHA256 {expected[key]['sha256']}")
    if problems:
        raise PrepareError(problems)
    identity = target_identity(defn.target_pdb, list(defn.constraint.chain_ids))
    try:
        hotspots = translate_hotspots(defn.constraint.hotspots, identity)
    except ValueError as exc:
        raise PrepareError(f"wrong target: hotspots do not map onto the target structure: {exc}") from None
    try:
        data, context_sha = load_context(defn.context_path)
        environment_for_context(defn.context_path, ResolvedTarget(
            name=defn.campaign.target.name, target_id=defn.constraint.target_id,
            config_path=defn.constraint_path, pdb_path=defn.target_pdb, registered=False))
    except (OSError, ValueError) as exc:
        raise PrepareError(f"target context: {exc}") from None
    return {"structure": _ref(defn.target_pdb), "residue_map": _ref(defn.residue_map),
            "context": {**_ref(defn.context_path), "context_sha256": context_sha},
            "chains": {entry["chain"]: len(entry["sequence"]) for entry in identity.get("chains", [identity])},
            "hotspots_sequence": hotspots}


def build_target_profile(defn: Definition) -> dict:
    """Frozen ``target_profile`` of the tranche config (every residue mapped and checked)."""
    from Bio.PDB import PDBParser
    from .output_identity import chain_sequences
    rows = list(csv.DictReader(defn.residue_map.open(), delimiter="\t"))
    model = PDBParser(QUIET=True).get_structure("target", str(defn.target_pdb))[0]
    from .campaign_profiles import STRUCTURAL_GOAL_PROFILE
    if defn.campaign.execution.campaign_goal_profile == STRUCTURAL_GOAL_PROFILE:
        from .campaign.structural_definition import checked_residue_mapping
        mapping = checked_residue_mapping(defn, model, rows)
    else:
        mapping = _legacy_residue_mapping(defn, model, rows)
    sequences = chain_sequences(defn.target_pdb)
    return {"target_id": defn.constraint.target_id, "target_chains": list(defn.constraint.chain_ids),
            "scope": defn.template["target"]["scope"], "structure_sha256": file_sha256(defn.target_pdb),
            "sequence_sha256": digest({c: list(sequences[c]) for c in defn.constraint.chain_ids}),
            "residue_mapping": mapping, "mapping_sha256": digest(mapping)}


def _legacy_residue_mapping(defn, model, rows):
    """Map target residues through the residue map; mature falls back to the UniProt position."""
    from Bio.SeqUtils import seq1
    by_key = {(r["chain"], int(r["prepared_position"])): r for r in rows if r.get("prepared_position")}
    mapping = []
    for chain in defn.constraint.chain_ids:
        for residue in model[chain]:
            if residue.id[0] != " " or "CA" not in residue:
                continue
            row = by_key.get((chain, residue.id[1]))
            if row is None or seq1(residue.resname) != row["canonical_aa"]:
                raise PrepareError(f"wrong target: residue map does not cover {chain}{residue.id[1]} {residue.resname}")
            mapping.append({"pdb": [chain, residue.id[1], residue.id[2].strip(), residue.resname],
                            "canonical": int(row["uniprot_position"]), "mature": int(row.get("mature_position") or row["uniprot_position"])})
    return mapping


# ---------------------------------------------------------------------------
# Launch parameters (required; never inferred)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Launch:
    worker_gpus: tuple
    max_wall_h: float
    worker_budget_gpu_h: float
    provider_max_attempts: int
    seed: int
    cpus_per_task: int
    mem_gb: int
    account: str
    partition: str
    gpu_type: str
    #: Logical index of the allocation GPU that serves a local model (vllm profiles);
    #: None for Claude CLI profiles, which use no local GPU.
    llm_gpu: str | None = None

    def as_dict(self) -> dict:
        return {"worker_gpus": list(self.worker_gpus), "max_wall_h": self.max_wall_h,
                "worker_budget_gpu_h": self.worker_budget_gpu_h, "provider_max_attempts": self.provider_max_attempts,
                "seed": self.seed, "cpus_per_task": self.cpus_per_task, "mem_gb": self.mem_gb,
                "account": self.account, "partition": self.partition, "gpu_type": self.gpu_type,
                "llm_gpu": self.llm_gpu,
                # Recorded only when a GPU is spent on a served model, so a Claude CLI run_manifest.json
                # carries no allocation fields. For a local-model run these make the
                # SU/GPU-h denominator explicit instead of implied.
                **({} if self.llm_gpu is None else
                   {"allocation_gpus": len(self.worker_gpus) + 1, "charged_worker_gpus": len(self.worker_gpus),
                    "charged_worker_gpu_basis": "the served-model GPU is not a scientific worker"})}


def parse_launch(*, worker_gpus, max_wall_h, worker_budget_gpu_h, provider_max_attempts, seed,
                 cpus_per_task, mem_gb, account, partition, gpu_type="h100", llm_gpu=None) -> Launch:
    """Budgets, wall and workers are explicit; a missing value fails closed."""
    missing = [name for name, value in (("--worker-gpus", worker_gpus), ("--max-wall-h", max_wall_h),
                                        ("--worker-budget-gpu-h", worker_budget_gpu_h),
                                        ("--provider-max-attempts", provider_max_attempts), ("--seed", seed),
                                        ("--cpus-per-task", cpus_per_task), ("--mem-gb", mem_gb),
                                        ("--account", account), ("--partition", partition)) if value is None]
    if missing:
        raise PrepareError("budget missing: required launch parameters absent: " + ", ".join(missing)
                           + " (no budget, wall or worker allocation is ever inferred)")
    gpus = tuple(g.strip() for g in str(worker_gpus).split(",") if g.strip())
    if not gpus or len(set(gpus)) != len(gpus) or not all(g.isdecimal() for g in gpus):
        raise PrepareError("--worker-gpus must list unique logical GPU indices")
    reserved = None if llm_gpu in (None, "") else str(llm_gpu).strip()
    if reserved is None:
        # A Claude CLI campaign uses no local GPU, so every allocation GPU is a worker.
        if sorted(int(g) for g in gpus) != list(range(len(gpus))):
            raise PrepareError("--worker-gpus must be the consecutive allocation indices 0..N-1 (no LLM GPU)")
    else:
        # A vllm-profile campaign serves the model on one allocation GPU.
        # The allocation is still 0..N; that GPU is simply not a scientific worker, and --worker-budget-gpu-h
        # is charged on the workers only (3 x wall, not 4 x wall).
        if not reserved.isdecimal() or reserved in gpus:
            raise PrepareError("--llm-gpu must be an allocation GPU index that is not a worker GPU")
        if sorted(int(g) for g in (*gpus, reserved)) != list(range(len(gpus) + 1)):
            raise PrepareError("--worker-gpus plus --llm-gpu must be the consecutive allocation "
                               "indices 0..N (one served model, the rest scientific workers)")
    wall = _number(max_wall_h, "--max-wall-h")
    budget = _number(worker_budget_gpu_h, "--worker-budget-gpu-h")
    if budget > len(gpus) * wall + 1e-9:
        raise PrepareError(f"--worker-budget-gpu-h {budget} exceeds the allocation's worker GPU-h "
                           f"({len(gpus)} workers x {wall} h)")
    attempts = _integer(provider_max_attempts, "--provider-max-attempts", minimum=1)
    cpus = _integer(cpus_per_task, "--cpus-per-task", minimum=len(gpus))
    for label, value in (("--account", account), ("--partition", partition), ("--gpu-type", gpu_type)):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
            raise PrepareError(f"{label} must be a plain Slurm token")
    return Launch(worker_gpus=gpus, max_wall_h=wall, worker_budget_gpu_h=budget, provider_max_attempts=attempts,
                  seed=_integer(seed, "--seed", minimum=0), cpus_per_task=cpus,
                  mem_gb=_integer(mem_gb, "--mem-gb", minimum=1), account=account, partition=partition,
                  gpu_type=gpu_type, llm_gpu=reserved)


# ---------------------------------------------------------------------------
# Receipt registry
# ---------------------------------------------------------------------------

def load_registry(path: Path, defn: Definition, *, require_qualification=True) -> dict:
    """``trex.receipt-registry.v1``: every listed reference is integrity-checked."""
    path = Path(path).expanduser().resolve()
    value = _json(path)
    allowed = {"schema", "campaign", "target_structure_sha256", "evaluator", "methods", "observations",
               "proton", "acceptance", "llm_provider", "methods_runtime", "notes"}
    if value.get("schema") != REGISTRY_SCHEMA or set(value) - allowed:
        raise PrepareError(f"{path}: not a {REGISTRY_SCHEMA} registry (allowed keys {sorted(allowed)})")
    reusable = _reusable_target_input(defn)
    if require_qualification and not reusable and value.get("campaign") != defn.template["template_id"]:
        raise PrepareError("Receipt registry belongs to another campaign template")
    from .execution.acceptance_scope import target_qualification_matches
    if require_qualification and not target_qualification_matches(value.get("target_structure_sha256"),
                                       defn.template["target"]["structure"]["sha256"], reuse=reusable):
        raise PrepareError("wrong target: receipt registry is bound to another target structure")
    out = {"path": str(path), "sha256": file_sha256(path), "methods": {}, "observations": {},
           "acceptance": {}, "proton": {}}
    evaluator = value.get("evaluator") or {}
    if require_qualification and "preflight_report" in evaluator:
        out["evaluator"] = _checked_ref(evaluator["preflight_report"], "evaluator.preflight_report")
        # Preflights of models 2-5 (a strict judgement may draw any of the five multimer models).
        reports = evaluator.get("model_reports", {})
        if not isinstance(reports, dict):
            raise PrepareError("evaluator.model_reports: expected {model name: {path, sha256}}")
        if reports:
            out["evaluator"]["model_reports"] = {name: _checked_ref(ref, f"evaluator.model_reports.{name}")
                                                 for name, ref in reports.items()}
    if not require_qualification and "canary_input" in evaluator:
        canary = copy.deepcopy(evaluator["canary_input"])
        for path_key, hash_key in (("path", "file_sha256"), ("reference_path", "reference_sha256")):
            _checked_ref({"path": canary[path_key], "sha256": canary[hash_key]}, "evaluator.canary_input")
        out["evaluator_canary_input"] = canary
    candidates = (defn.template["method_catalog"]
                  if defn.template.get("configuration_authority") == "campaign_yaml_v1" else defn.methods)
    unknown = sorted(set(value.get("methods", {})) - set(candidates))
    if unknown:
        raise PrepareError(f"Registry lists methods that are not campaign candidates: {unknown}")
    for family, ref in (value.get("methods") or {}).items():
        if not require_qualification and "execution_contract" in ref:
            from .qualification.policy import execution_contract
            out["methods"][family] = {"execution_contract": execution_contract(ref["execution_contract"])}
        else:
            out["methods"][family] = _checked_ref(ref, f"methods.{family}")
    unknown = sorted(set(value.get("observations", {})) - set(defn.template["observations"]))
    if unknown and not reusable:
        raise PrepareError(f"Registry lists observation protocols that are not campaign candidates: {unknown}")
    for protocol_id, ref in (value.get("observations") or {}).items():
        checked = ({"execution_contract": copy.deepcopy(ref["execution_contract"])}
                   if not require_qualification and "execution_contract" in ref
                   else _checked_ref(ref, f"observations.{protocol_id}"))
        if protocol_id in defn.template["observations"]:
            out["observations"][protocol_id] = {**checked, "config": dict(ref.get("config") or {})}
    if reusable and require_qualification:
        out["qualification_input_binding"] = {
            "tested_campaign": value.get("campaign"),
            "tested_target_structure_sha256": value["target_structure_sha256"],
            "run_target_structure_sha256": defn.template["target"]["structure"]["sha256"],
            "unselected_observation_protocols": unknown}
    for kind, ref in ((value.get("acceptance") or {}) if require_qualification else {}).items():
        from .execution.production import ACCEPTANCE_KINDS
        if kind not in ACCEPTANCE_KINDS:
            raise PrepareError(f"Unknown acceptance receipt kind {kind}")
        out["acceptance"][kind] = _checked_ref(ref, f"acceptance.{kind}")
    proton = value.get("proton") or {}
    if set(proton) - {"runtime_manifest", "python", "ph_p1_qualification"}:
        raise PrepareError("proton registry section allows runtime_manifest, python, ph_p1_qualification")
    for key, ref in proton.items():
        out["proton"][key] = _checked_ref(ref, f"proton.{key}")
    for key in ("llm_provider", "methods_runtime"):
        if key in value and (key != "llm_provider" or require_qualification):
            out[key] = _checked_ref(value[key], key)
    return out


# ---------------------------------------------------------------------------
# Evaluator preflight (canonical L on this source)
# ---------------------------------------------------------------------------

def _reusable_target_input(defn: Definition) -> bool:
    from .campaign_profiles import STRUCTURAL_GOAL_PROFILE
    return (defn.campaign.execution.campaign_goal_profile == STRUCTURAL_GOAL_PROFILE
            and "resolved_parts" in defn.template)


def check_evaluator(ref: dict | None, defn: Definition, *, source_root: Path, canonical_evaluation_attempt_cap_s: float,
                    all_models: bool = True) -> dict:
    """Verify predictor/source evidence; generic input binding is checked separately."""
    from .af2_chain_identity import _chain_residues, _sequence_hash
    from .af2_observation import verify_observation
    from .execution.tranche_controller import TrancheController, evaluator_profile
    if ref is None:
        raise PrepareError("evaluator: registry lacks evaluator.preflight_report (canonical L preflight on this "
                           "source; runbook step 1)")
    path = Path(ref["path"])
    report = _json(path)
    try:
        verify_observation(report, path.parent)
        profile = evaluator_profile(report)
        TrancheController._verify_evaluator(SimpleNamespace(evaluator=profile, observation_profile=defn.campaign.execution.canonical_observation_profile),
                                            report)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise PrepareError(f"evaluator: preflight report does not verify: {type(exc).__name__}: {exc}") from None
    problems = []
    runner = report["evaluator_provenance"].get("runner_files") or {}
    stale = sorted(name for name, sha in runner.items()
                   if not (source_root / "trex" / name).is_file() or file_sha256(source_root / "trex" / name) != sha)
    if not runner or stale:
        problems.append(f"evaluator: preflight report was produced by other AF2 runner source {stale or 'unknown'}; "
                        "run the canonical L evaluator preflight on this source (runbook step 1)")
    target = _chain_residues(defn.target_pdb)
    expected = sorted(_sequence_hash(target[c]) for c in defn.constraint.chain_ids)
    chains = report.get("prediction_chains") or {}
    observed = sorted(chains.get("sequence_sha256", {}).get(c) for c in chains.get("target_chains", []))
    if observed != expected and not _reusable_target_input(defn):
        problems.append("wrong target: evaluator preflight predicted another target chain set")
    wall = report.get("runtime_wall_seconds")
    if type(wall) not in (int, float) or not wall < canonical_evaluation_attempt_cap_s:
        problems.append(f"evaluator: canonical_evaluation_attempt_cap_s {canonical_evaluation_attempt_cap_s} does not exceed the preflight "
                        f"runtime_wall_seconds {wall}")
    from .af2_models import CANDIDATE_HASH_MODEL_RULE, MULTIMER_MODELS, model_rule
    if all_models and model_rule(defn.campaign.execution.canonical_observation_profile) == CANDIDATE_HASH_MODEL_RULE:
        # Every model a strict judgement may draw has its own preflight on this source and target.
        others = ref.get("model_reports") if isinstance(ref.get("model_reports"), dict) else {}
        for name in MULTIMER_MODELS[1:]:
            other = others.get(name)
            try:
                if not isinstance(other, dict):
                    raise ValueError("missing")
                other_report = _json(Path(other["path"]))
                verify_observation(other_report, Path(other["path"]).parent)
                if evaluator_profile(other_report) != profile:
                    raise ValueError("another evaluator identity than the model_1 preflight")
                TrancheController._verify_evaluator(SimpleNamespace(
                    evaluator=profile, observation_profile=defn.campaign.execution.canonical_observation_profile),
                    other_report, expected_model=name)
                other_wall = other_report.get("runtime_wall_seconds")
                if type(other_wall) not in (int, float) or not other_wall < canonical_evaluation_attempt_cap_s:
                    raise ValueError(f"runtime_wall_seconds {other_wall} reaches the attempt cap")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                problems.append(f"evaluator: {name} preflight (evaluator.model_reports) does not verify: {exc}")
    if problems:
        raise PrepareError(problems)
    return {"report": ref, "profile": profile, "runtime_wall_seconds": wall}


# ---------------------------------------------------------------------------
# Method, observation and pH-lane selection (receipt-backed under --certify)
# ---------------------------------------------------------------------------

def _receipt_scope(receipt: dict, family: str, target_sha: str, evaluator_sha: str, label: str,
                   *, reuse_target=False):
    """Fatal scope errors (registry wrong) versus staleness (``None`` or a reason)."""
    if receipt.get("schema") != METHOD_RECEIPT_SCHEMA or receipt.get("method_family") != family:
        raise PrepareError(f"{label}: not a {METHOD_RECEIPT_SCHEMA} receipt for {family}")
    from .execution.acceptance_scope import target_qualification_matches
    if not target_qualification_matches(receipt.get("target_profile_sha256"), target_sha, reuse=reuse_target):
        raise PrepareError(f"wrong target: {label} receipt is bound to another target profile")
    if receipt.get("evaluator_profile_sha256") != evaluator_sha:
        return "bound to another canonical L evaluator profile; requalify on this evaluator"
    return None


def official_default_problems(defn: Definition, family: str, receipt: dict) -> list:
    """The qualified domain must contain the method's initial and official defaults.

    The initial length range is the campaign's declared search request
    (execution.binder_length_request) for generators; parent-bound redesign has none.
    A narrowing is admissible only through a recorded budget_decision with evidence.
    """
    from .length_policy import LengthPolicyError, parse_request_declaration, qualified_domain, requires_qualified_domain
    from .methods.official_defaults import containment_problems
    execution = defn.campaign.execution
    initial_length = qualified = None
    if requires_qualified_domain(family):
        declared = parse_request_declaration(execution.binder_length_request)
        request = declared.get(family) or declared.get("default")
        if request is not None:
            initial_length = tuple(request)
            try:
                domain = qualified_domain(receipt)
            except LengthPolicyError:
                domain = None
            qualified = (domain.lo, domain.hi) if domain is not None else None
    return containment_problems(family, receipt.get("native_parameters") or {},
                                budget_decisions=receipt.get("budget_decisions"),
                                qualified_length=qualified, initial_length=initial_length,
                                mcts_default=execution.complexa_mcts_initial_default,
                                observation_profile=execution.canonical_observation_profile)


def main_scope(defn: Definition) -> dict:
    """Resolve authored exclusions before selecting existing runtime allowlists."""
    from .campaign_objective import execution_scope
    from .target_context import load_context
    data, _sha = load_context(defn.context_path)
    scope = execution_scope(data) or {"post_only_methods": [], "post_only_observations": []}
    catalog = (defn.template["method_catalog"] if defn.template.get("configuration_authority") == "campaign_yaml_v1"
               else defn.methods)
    if set(scope["post_only_methods"]) - set(catalog):
        raise PrepareError("POST-only scope names methods outside this campaign template")
    observations = defn.template["observations"]
    if set(scope["post_only_observations"]) - set(observations):
        raise PrepareError("POST-only scope names protocols outside this campaign template")
    if any(observations[p]["kind"] == "af2_refold" for p in scope["post_only_observations"]):
        raise PrepareError("Canonical evaluation cannot be deferred to POST")
    return scope


def select_methods(defn: Definition, registry: dict, *, target_profile: dict, evaluator: dict,
                   source_root: Path, require_qualification=True) -> dict:
    """Receipt-backed methods (without certification: methods with a valid execution contract)
    are selected; every other candidate records all its reasons.

    Scope errors (another target, not a method receipt for that family) are fatal;
    status, staleness (source/runtime/evaluator drift) and length-policy problems make
    the method unavailable for this run.
    """
    from .design_contracts import length_range
    from .execution.production import PRODUCTION_MODE, RUNTIME_SOURCE_PROFILE, _capability_problem
    from .length_policy import LengthDomain, LengthPolicyError, intersect, qualified_domain, requires_qualified_domain
    from .methods.resolve import ReceiptVerifier
    reusable = _reusable_target_input(defn)
    target_sha, evaluator_sha = digest(target_profile), digest(evaluator["profile"])
    verifier = ReceiptVerifier(target_profile_sha256=target_sha, evaluator_profile_sha256=evaluator_sha,
                               mode=PRODUCTION_MODE, repo_root=source_root,
                               reuse_target_qualification=reusable)
    search = LengthDomain(*length_range(defn.campaign.execution.binder_length_limits),
                          "execution.binder_length_limits")
    campaign_scope = main_scope(defn)
    rows = {}
    for family, spec in defn.methods.items():
        ref = registry["methods"].get(family)
        row = {"family": family, "lane": spec["lane"], "provider": spec["provider"]}
        if family == "pxdesign" and "methods_runtime" in registry:
            runtime = (_json(registry["methods_runtime"]["path"]).get("methods") or {}).get("pxdesign", {})
            if "target_msas" in runtime:
                row["target_msa_modes"] = {key: item.get("msa_mode")
                                           for key, item in runtime["target_msas"].items()}
                modes = set(row["target_msa_modes"].values())
                row["msa_mode"] = next(iter(modes)) if len(modes) == 1 else "mixed"
            else:
                row["msa_mode"] = runtime.get("msa_mode")
        if family in campaign_scope["post_only_methods"]:
            rows[family] = {**row, "status": "unavailable", "reason": "target objective: POST-only method"}
            continue
        if not require_qualification:
            from .qualification.policy import execution_contract
            from .methods.registry import MethodRegistry
            from .methods.resolve import _check_qualified_domain, _output_bound
            from .backend_contracts import check_target_support
            try:
                if ref is None:
                    raise ValueError("execution contract missing; supply native_parameters, output_bound_semantics and control_support")
                source = ref.get("execution_contract") if "execution_contract" in ref else _json(ref["path"])
                contract = execution_contract(source)
                if family == 'proton_pottsmpnn_redesign':
                    from .proton.contracts import independent_campaign_contract
                    from .proton.profiles import profile_from_config
                    solver = profile_from_config(defn.template['proton'])
                    contract = independent_campaign_contract(contract, profile=solver)
                method = MethodRegistry.discover().require(family)
                check_target_support(SimpleNamespace(target=defn.constraint), method.inputs.target_support)
                _check_qualified_domain(family, method, contract["native_parameters"])
                _output_bound(family, contract["output_bound_semantics"])
                domain = qualified_domain(contract)
                if domain is not None:
                    intersect([domain, search])
                elif requires_qualified_domain(family):
                    raise ValueError("execution contract must declare the method's length domain")
                rows[family] = {**row, "status": "selected", "reason": None,
                    "certification": "not_requested", "capability": {"execution_contract": contract}}
            except (ValueError, KeyError, TypeError) as exc:
                rows[family] = {**row, "status": "unavailable", "reason": str(exc)}
            continue
        if ref is None:
            rows[family] = {**row, "status": "unavailable", "reason":
                           "no method qualification receipt in the registry" if reusable else
                           "no target-specific qualification receipt in the registry"}
            continue
        row["receipt"] = ref
        receipt = _json(ref["path"])
        reasons = []
        reuse = reusable and spec["lane"] == "core"
        scope = _receipt_scope(receipt, family, target_sha, evaluator_sha, f"methods.{family}",
                               reuse_target=reuse)
        if reuse:
            from .backend_contracts import check_target_support
            from .methods.registry import MethodRegistry
            method = MethodRegistry.discover().require(family)
            try:
                check_target_support(SimpleNamespace(target=defn.constraint), method.inputs.target_support)
            except ValueError as exc:
                reasons.append(f"unsupported target input: {exc}")
            row["qualification_input_binding"] = {
                "tested_target_profile_sha256": receipt.get("target_profile_sha256"),
                "run_target_profile_sha256": target_sha,
                "basis": "Common software evidence reused; current input checked separately. No observations imported."}
        if scope:
            reasons.append(scope)
        entry = {"qualification_receipt": ref["path"], "qualification_sha256": ref["sha256"]}
        if receipt.get("status") != "qualified":
            reasons.append(f"receipt status {receipt.get('status')!r}: only status=qualified authorizes production")
        if not scope:
            try:
                verifier(family, entry)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                reasons.append(f"stale receipt: {exc} (requalify on this source/runtime)")
        try:
            problem = _capability_problem(family, entry, source_profile=RUNTIME_SOURCE_PROFILE, packages=None)
        except ValueError as exc:
            problem = str(exc)
        if problem and problem not in reasons and receipt.get("status") == "qualified":
            reasons.append(problem)
        if family == "proton_pottsmpnn_redesign":
            from .proton.profiles import profile_from_config, profile_digest
            expected = profile_digest(profile_from_config(defn.template["proton"]))
            if receipt.get("solver_profile_sha256") != expected:
                reasons.append("pH lane receipt must name the resolved solver profile "
                               f"{defn.template['proton']['solver_profile_id']} ({expected})")
        # An exact-length family's binder length is enforced at dispatch (length_policy), not here.
        if spec["lane"] == "core":
            try:
                domain = qualified_domain(receipt)
                if domain is not None:
                    intersect([domain, search])
                elif requires_qualified_domain(family):
                    # Dispatch would be a permanent length_policy skip.
                    reasons.append("a generator receipt must declare its qualified length domain "
                                   "(length_domain {minimum, maximum} or native_parameters length rules)")
            except LengthPolicyError as exc:
                reasons.append(f"qualified length domain does not meet the campaign search domain: {exc}")
            reasons.extend(official_default_problems(defn, family, receipt))
        rows[family] = {**row, "status": "unavailable" if reasons else "selected",
                        "reason": "; ".join(reasons) or None, "capability": entry}
    return rows


def require_selection(rows: dict, required=()) -> None:
    """Fail closed without a selected core method or operator-required method (receipt-backed under --certify)."""
    core = [f for f, r in rows.items() if r["lane"] == "core" and r["status"] == "selected"]
    problems = [f"required method {f} is not receipt-backed: {rows.get(f, {}).get('reason', 'not a candidate')}"
                for f in required if f not in rows or rows[f]["status"] != "selected"]
    if not core:
        problems.append("no receipt-backed core method: " + "; ".join(
            f"{f}: {r['reason']}" for f, r in rows.items() if r["lane"] == "core"))
    if problems:
        raise PrepareError(problems)


def select_proton(defn: Definition, registry: dict, rows: dict, *, launch: Launch, total_gpu_h: float) -> tuple:
    """The optional pH lane: complete receipts -> frozen proton block, else unavailable."""
    from .proton.profiles import profile_from_config, profile_digest
    from .proton.parent_policy import criteria as parent_criteria
    family = "proton_pottsmpnn_redesign"
    row = rows.get(family)
    if row is None:
        return None, None
    proton = defn.template["proton"]
    if "runtime_lane" in proton:
        lane = _decision_value(proton["runtime_lane"])
        if lane == "disabled":
            reason = ("the pH lane is the POST stage outside the campaign; "
                      "the campaign runtime lane is disabled (no pH reservation)")
            rows[family] = {**row, "status": "unavailable", "reason": reason}
            return None, reason
        if lane != "campaign_secondary_v1":
            raise PrepareError("proton.runtime_lane must be disabled or the explicit secondary opt-in campaign_secondary_v1")
        # Optional integration into the main campaign. It is still subject to every
        # scope, capability, solver, reservation and parent-admission check below.
        from .campaign_objective import secondary_goals
        from .target_context import load_context
        if not secondary_goals(load_context(defn.context_path)[0]):
            raise PrepareError("campaign_secondary_v1 requires explicit secondary goals")
    if family in main_scope(defn)["post_only_methods"]:
        reason = "target objective: POST-only method"
        rows[family] = {**row, "status": "unavailable", "reason": reason}
        return None, reason
    missing = [k for k in ("runtime_manifest", "python") if k not in registry["proton"]]
    if row["status"] != "selected" or missing:
        reason = row.get("reason") or f"pH lane runtime missing in registry: {missing}"
        rows[family] = {**row, "status": "unavailable", "reason": reason}
        return None, reason
    fraction = _decision_value(proton["max_gpu_fraction"])
    budget_scope = _decision_value(proton.get("budget_scope", "pilot"))
    if budget_scope not in {"pilot", "campaign"}:
        raise PrepareError("Unknown Proton budget scope")
    shared = budget_scope == "campaign"
    if (shared and fraction != 1) or (not shared and not 0 < fraction <= 0.1):
        raise PrepareError("Shared goal budget requires the whole campaign (fraction 1)" if shared else
                           "pH reservation fraction (proton.max_gpu_fraction) must be in (0, 0.1]")
    total_cpu = float(launch.cpus_per_task * launch.max_wall_h)
    cpu_fraction = _decision_value(proton["cpu_fraction"])
    if shared and cpu_fraction != 1:
        raise PrepareError("Shared goal budget uses the whole-campaign CPU ceiling")
    block = {
        "solver_profile_sha256": profile_digest(profile_from_config(proton)),
        "parent_criteria": parent_criteria(defn.campaign.execution.proton_parent_criteria),
        "limits": {**({"scope": "campaign"} if shared else {}),
                   "gpu_h": fraction * total_gpu_h, "cpu_core_h": cpu_fraction * total_cpu,
                   "total_cpu_core_h": total_cpu, "max_gpu_fraction": fraction},
        "L_cpu_threads": launch.cpus_per_task // len(launch.worker_gpus),
        "auto_prepare_stage_a": _decision_value(proton.get("auto_prepare_stage_a", True)),
        "allow_retrospective_tau": _decision_value(proton["allow_retrospective_tau"]),
        **({"ph_p2_enabled": _decision_value(proton["ph_p2_enabled"])} if "ph_p2_enabled" in proton else {}),
        "release_on_lane_unavailable_after_s": _decision_value(proton["release_on_lane_unavailable_after_s"]),
        "release_unused_if_no_eligible_parent_after_gpu_h":
            _decision_value(proton["release_unused_if_no_eligible_parent_after_fraction"]) * total_gpu_h,
        "center_preparation": {"runtime_manifest": registry["proton"]["runtime_manifest"]["path"],
                               "runtime_manifest_sha256": registry["proton"]["runtime_manifest"]["sha256"],
                               "cpu_threads": proton["center_preparation"]["cpu_threads"],
                               "timeout_s": proton["center_preparation"]["timeout_s"]},
        "python": registry["proton"]["python"]["path"], "python_sha256": registry["proton"]["python"]["sha256"],
        "pilot_block_caps": {k: proton["pilot_block_caps"][k] for k in ("native_gpu_h", "native_cpu_core_h")},
    }
    for key in ('solver_profile', 'assay_endpoints'):
        if key in proton:
            block[key] = copy.deepcopy(proton[key])
    if "ph_p1_qualification" in registry["proton"]:
        block["ph_p1_qualification"] = registry["proton"]["ph_p1_qualification"]
    # Absent keys keep the profile defaults. Explicit secondary policies must
    # reach the same frozen controller config consumed by blinding and calibration.
    if "prospective_tau_blinding" in proton:
        block["prospective_tau_blinding"] = _decision_value(proton["prospective_tau_blinding"])
    if 'geometry_admission_policy' in proton:
        block['geometry_admission_policy'] = _decision_value(proton['geometry_admission_policy'])
    if "tau_calibration" in proton:
        block["tau_calibration"] = copy.deepcopy(proton["tau_calibration"])
    if "stage_b_preparation" in proton:
        # An explicit setting is kept in the frozen record.
        # Independent preparation does not require a prior stage or tau.
        stage_b = _decision_value(proton["stage_b_preparation"])
        if stage_b != "disabled":
            block["stage_b_preparation"] = stage_b
    from .execution.tranche_controller import _config_options
    from .proton.preparation import settings
    try:
        _config_options({"proton": block, 'observation_profile':defn.campaign.execution.canonical_observation_profile})
        from .proton.blinding import policy as tau_policy
        tau_policy({"proton": block}, defn.campaign.execution.canonical_observation_profile)
        # The controller-start guard (require_controller_profile) runs at prepare time, so a
        # solver profile of another campaign/direction fails here instead of at launch.
        from .proton.profiles import require_controller_profile
        require_controller_profile(defn.campaign.execution.canonical_observation_profile, block)
    except ValueError as exc:
        raise PrepareError(f"pH lane config invalid: {exc}") from None
    prepared = settings({"proton": block})
    if not prepared["enabled"]:
        raise PrepareError(f"Automatic Stage A preparation config invalid: {prepared['reason']}")
    return block, None


def select_geometry_review(defn: Definition) -> dict | None:
    """Freeze no separate geometry review by default.

    An explicit review configuration in the template is validated and frozen. Resuming a
    frozen run uses its existing config and does not pass through this preparation step.
    """
    raw = defn.template["tranche_controller"].get("geometry_review")
    if raw is None:
        return {"enabled": False}
    if (not isinstance(raw, dict) or set(raw) - {"enabled", "rule_profile", "target_binding"}
            or type(raw.get("enabled", True)) is not bool):
        raise PrepareError("geometry_review accepts enabled (boolean) and a registered rule_profile")
    from .observations.protocols import geometry_rule_profile
    if raw.get("enabled") is False and "rule_profile" not in raw:
        return copy.deepcopy(raw)
    try:
        geometry_rule_profile(raw.get("rule_profile"))
    except (KeyError, ValueError, TypeError) as exc:
        raise PrepareError(f"geometry_review rule_profile invalid: {exc}") from None
    return copy.deepcopy(raw)


def select_observations(defn: Definition, registry: dict, rows: dict, *, target_profile: dict,
                        evaluator: dict, canonical_evaluation_attempt_cap_s: float, mode: str = "campaign_production",
                        require_qualification=True) -> tuple:
    """Configured advisory protocols are receipt-backed and qualified (without certification: their
    execution inputs are checked instead); others are unavailable."""
    from .observations import protocols
    adapter = SimpleNamespace(target_profile=target_profile, evaluator=evaluator["profile"],
                              config={"mode": mode, "require_qualification": require_qualification},
                              observation_profile=defn.campaign.execution.canonical_observation_profile)
    scope = main_scope(defn)
    configured, status = {}, {}
    for protocol_id, spec in defn.template["observations"].items():
        if protocol_id in scope["post_only_observations"]:
            status[protocol_id] = {"lane": spec["lane"], "status": "unavailable",
                                   "reason": "target objective: POST-only observation"}
            continue
        if spec["kind"] == "af2_refold":
            configured[protocol_id] = {"kind": "af2_refold", "qualified": require_qualification,
                **({"qualification_status": "not_requested", "executable": True} if not require_qualification else {})}
            status[protocol_id] = {"lane": "core", "status": "configured"}
            continue
        ref = registry["observations"].get(protocol_id)
        reason = None
        if ref is None and require_qualification:
            # A common receipt that did not rebind to this target keeps its reason.
            reason = ((registry.get("observation_rebind_failures") or {}).get(protocol_id)
                      or "no observation qualification receipt in the registry")
        lane_requirement = spec.get("requires_lane")
        if reason is None and lane_requirement and rows.get(lane_requirement, {}).get("status") != "selected":
            reason = f"requires the {lane_requirement} lane, which is unavailable"
        entry = {"kind": spec["kind"]}
        if reason is None:
            if require_qualification:
                entry.update(qualification_receipt=ref["path"], qualification_sha256=ref["sha256"])
            else:
                source = (ref.get("execution_contract") if "execution_contract" in (ref or {}) else
                          _json(ref["path"]) if ref else {})
                entry["execution_contract"] = {k: copy.deepcopy(source[k]) for k in
                                               ("runtime_identity", "predictor_runtime") if k in source}
            for key, source in (spec.get("config") or {}).items():
                entry[key] = str(defn.package_root) if source == "target.package_root" else source
            extra = (ref or {}).get("config", {})
            allowed = set(spec.get("registry_config_keys", ()))
            if set(extra) - allowed:
                raise PrepareError(f"observations.{protocol_id}.config allows only {sorted(allowed)}")
            entry.update(extra)
            missing = [k for k in spec.get("required_registry_config", ()) if k not in entry]
            if missing:
                reason = f"registry config lacks {missing}"
        if reason is None and require_qualification:
            receipt = _json(ref["path"])
            if receipt.get("target_profile_sha256") != digest(target_profile):
                raise PrepareError(f"wrong target: observations.{protocol_id} receipt is bound to another target")
            try:
                receipt = protocols.verify_qualification(adapter, protocol_id, entry)
                if receipt["status"] != "qualified":
                    reason = f"receipt status {receipt['status']!r}: only status=qualified authorizes production"
                elif protocols.attempt_cap_s(SimpleNamespace(config={"canonical_evaluation_attempt_cap_s": canonical_evaluation_attempt_cap_s}),
                                             protocol_id, entry) is None:
                    reason = "attempt_cap_s not configured"
                else:
                    protocols.package_files(protocol_id, entry)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                reason = f"receipt does not verify on this source: {exc}"
        if reason is None and not require_qualification:
            try:
                if protocols.attempt_cap_s(SimpleNamespace(config={"canonical_evaluation_attempt_cap_s": canonical_evaluation_attempt_cap_s}),
                                           protocol_id, entry) is None:
                    raise ValueError("attempt_cap_s not configured")
                protocols.package_files(protocol_id, entry)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                reason = f"execution input invalid: {exc}"
        if reason:
            status[protocol_id] = {"lane": "optional", "status": "unavailable", "reason": reason}
        else:
            configured[protocol_id] = entry
            status[protocol_id] = {"lane": "optional", "status": "configured", "receipt": ref,
                                   "provider": spec.get("provider")}
    return configured, status


def check_provider_and_acceptance(defn: Definition, registry: dict, *, config=None, source_root=None) -> tuple:
    """Approval blockers: the real provider preflight and the three acceptance receipts."""
    from .execution.production import ACCEPTANCE_KINDS
    from .llm.profiles import PROFILES
    blockers, acceptance = [], {}
    if config is not None:
        from .observations.automatic import validate_binding
        try:
            validate_binding(config.get('automatic_observation'),
                             (config.get('campaign') or {}).get('observation_protocols', {}))
        except (ValueError, TypeError, KeyError) as exc:
            blockers.append('automatic_observation: ' + str(exc))
    profile = PROFILES[defn.campaign.llm.profile]
    model = profile.requested_model.split("/", 1)[1]
    provider = registry.get("llm_provider")
    if provider is None:
        blockers.append(f"llm_provider: no real {defn.campaign.llm.profile} provider preflight receipt "
                        "(scripts/qualify_claude_provider.py; runbook)")
    else:
        receipt = _json(provider["path"])
        resolved = str(receipt.get("resolved_model") or "")
        if profile.provider == "vllm":
            identity = receipt.get("identity") or {}
            alias = identity.get("served_alias_exact_match") or {}
            weights = identity.get("weights_manifest_digest") or {}
            operating = receipt.get("operating_point") or {}
            valid = (receipt.get("schema") == "trex.vllm-provider-qualification.v1"
                     and receipt.get("status") == "complete"
                     and receipt.get("requested_model") == profile.requested_model
                     and receipt.get("identity_requirement") == profile.identity_requirement
                     and resolved == model
                     and alias.get("requested") == model and alias.get("observed") == model
                     and model in alias.get("served_model_ids", [])
                     and weights.get("status") == "weights_manifest_verified"
                     and re.fullmatch(r"[0-9a-f]{64}", str(weights.get("content_sha256") or ""))
                     and operating.get("max_output_tokens") == profile.max_tokens
                     and operating.get("timeout_s") == profile.timeout_s
                     and operating.get("max_retries") == profile.max_retries
                     and operating.get("effort") == profile.effort
                     and operating.get("enable_thinking") == profile.enable_thinking
                     and operating.get("json_extraction") == profile.json_extraction)
        else:
            profile_identity_mismatch = (
                receipt.get("requested_effort") != profile.effort
                or receipt.get("llm_profile") != profile.name
                or receipt.get("llm_profile_sha256") != profile.as_record()["profile_sha256"]
            )
            valid = (receipt.get("schema") == PROVIDER_RECEIPT_SCHEMA
                     and receipt.get("status") == "complete"
                     and receipt.get("requested_model") == model
                     and not profile_identity_mismatch
                     and re.fullmatch(re.escape(model) + r"(?:-\d{8})?", resolved))
        if not valid:
            blockers.append(f"llm_provider: receipt does not match the complete {defn.campaign.llm.profile} model/effort preflight")
        elif profile.provider != "vllm" and "client_sha256" in receipt:
            # scripts/qualify_claude_provider.py records the SHA256 of the CLI client that
            # made the preflight call; it must be this run's (frozen) client.
            client = Path(source_root or REPO_ROOT) / "trex/llm/claude_cli_client.py"
            if receipt["client_sha256"] != file_sha256(client):
                blockers.append("llm_provider: receipt client_sha256 differs from this source's "
                                "trex/llm/claude_cli_client.py; re-run scripts/qualify_claude_provider.py")
    for kind in ACCEPTANCE_KINDS:
        ref = registry["acceptance"].get(kind)
        if ref is None:
            blockers.append(f"acceptance.{kind}: missing (runbook)")
            continue
        from .execution.acceptance_scope import validate as validate_acceptance
        try:
            if config is None and defn.template.get("configuration_authority") == "campaign_yaml_v1":
                raise ValueError("Resolved controller required to check acceptance applicability")
            validate_acceptance(_json(ref["path"]), config or {}, kind,
                                source_root=source_root or Path(__file__).resolve().parents[1])
        except (ValueError, OSError) as exc:
            blockers.append(f"acceptance.{kind}: {exc}")
            continue
        acceptance[kind] = ref
    return acceptance, blockers


# ---------------------------------------------------------------------------
# Source snapshot
# ---------------------------------------------------------------------------

def _git(checkout: Path, *args) -> bytes:
    try:
        return subprocess.run(["git", "-C", str(checkout), *args], check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PrepareError(f"the source must be a git checkout ({checkout}): {exc}") from None


def check_checkout(checkout: Path, *, allow_dirty: bool) -> str:
    status = _git(Path(checkout).resolve(), "status", "--porcelain").decode()
    if status.strip() and not allow_dirty:
        raise PrepareError("checkout has uncommitted changes; commit them or pass --allow-dirty-checkout "
                           "(the snapshot records every file either way)")
    return status


def snapshot_source(checkout: Path, destination: Path, *, allow_dirty: bool) -> dict:
    """Copy git-visible checkout files (tracked + untracked, not ignored) and record them."""
    checkout = Path(checkout).resolve()
    def git(*args):
        return _git(checkout, *args)
    names = [n for n in git("ls-files", "--cached", "--others", "--exclude-standard", "-z").decode().split("\0") if n]
    status = check_checkout(checkout, allow_dirty=allow_dirty)
    files = {}
    for name in sorted(names):
        source = checkout / name
        if not source.is_file():
            continue  # deleted but still indexed
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files[name] = file_sha256(target)
    return {"schema": "trex.source-manifest.v1", "checkout": str(checkout),
            "git_head": git("rev-parse", "HEAD").decode().strip(),
            "git_branch": git("rev-parse", "--abbrev-ref", "HEAD").decode().strip(),
            "git_status_porcelain": status, "files": files,
            "meaning": "full checkout manifest (audit); the activation pins runtime_closure_v2"}


# ---------------------------------------------------------------------------
# Profiles, campaign file and scripts
# ---------------------------------------------------------------------------

def evaluate_profile(path: Path) -> dict:
    """Variables an installation profile defines (bash-sourced like ``trex design --profile``)."""
    base = {k: os.environ[k] for k in ("PATH", "HOME", "USER", "LANG") if k in os.environ}
    script = 'set -a\nsource "$1"\nset +a\nexec env -0'
    result = subprocess.run(["bash", "-c", script, "trex-profile", str(path)], env=base, capture_output=True)
    if result.returncode != 0:
        raise PrepareError(f"installation profile {path} failed: {result.stderr.decode(errors='replace')[-500:]}")
    out = {}
    for item in result.stdout.split(b"\0"):
        if b"=" in item:
            key, value = item.split(b"=", 1)
            key, value = os.fsdecode(key), os.fsdecode(value)
            if base.get(key) != value and key not in {"SHLVL", "_", "PWD", "OLDPWD"}:
                out[key] = value
    return out


def _execution_env_keys() -> set:
    from .campaign.execution_policy import ExecutionConfig
    return set(ExecutionConfig().environment())


def _declaring_plugin(source_root: Path, family: str) -> tuple[str, str]:
    """``(provider, package)`` of the snapshot plugin whose own declaration names ``family``.

    The declaration is the plugin's ``trex.backends`` entry point in
    ``plugins/<package>/pyproject.toml`` (what installed discovery reads); its
    ``module:attribute`` value is the TREX_BACKEND_PLUGINS entry."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10: the same parser as ``tomli``
        import tomli as tomllib
    root = Path(source_root) / "plugins"
    found = []
    for project in sorted(root.glob("*/pyproject.toml")):
        points = tomllib.loads(project.read_text())["project"].get("entry-points", {}).get("trex.backends", {})
        if family in points:
            found.append((points[family], project.parent.name))
    if not found:
        raise PrepareError(f"evaluator {family!r} is not loaded and no plugin under {root} declares it as a "
                           "trex.backends entry point")
    if len(found) > 1:
        raise PrepareError(f"evaluator {family!r} is declared by several snapshot plugins "
                           f"{sorted(p for _, p in found)}; one family must have one definition")
    return found[0]


def plugin_environment(defn: Definition, rows: dict, observations: dict, source_root: Path) -> dict:
    providers, packages = [], []
    selected = [f for f, r in rows.items() if r["status"] == "selected"]
    for family in selected:
        spec = defn.methods[family]
        if spec["provider"] != "builtin":
            providers.append(spec["provider"])
            packages.extend(spec.get("plugin_packages", ()))
    for protocol_id, status in observations.items():
        spec = defn.template["observations"][protocol_id]
        if status["status"] == "configured" and spec.get("kind") == "af2_refold":
            # An alternate pose of an already claimed sequence uses the
            # canonical protocol through the advisory AF2 worker, not the
            # primary structure_refilter executor. Registration is not credit.
            from .observations.protocols import EXECUTION_ADAPTERS
            providers.append(EXECUTION_ADAPTERS["observation_af2"])
        if status["status"] == "configured" and spec.get("provider"):
            providers.append(spec["provider"])
            packages.extend(spec.get("plugin_packages", ()))
    if "resolved_parts" in defn.template:
        # Generic allowlists use registered MethodSpecs. Register the evaluator
        # used by each configured observation as well as its dispatch backend;
        # registration does not add it to enabled_families or broaden sample plans.
        from .methods.registry import MethodRegistry
        from .methods.spec import UnknownMethodError
        registry = MethodRegistry.discover()
        for protocol_id, status in observations.items():
            if status["status"] != "configured":
                continue
            observation = registry.observations.get(protocol_id)
            if observation is None:
                raise PrepareError(f"Observation is not registered: {protocol_id}")
            execution = observation.evaluation.execution_family
            if execution in {'observation_boltz2', 'observation_protenix'}:
                from .observations.protocols import EXECUTION_ADAPTERS
                providers.append(EXECUTION_ADAPTERS[execution])
                continue  # first-party observation worker; no generator plugin
            family = observation.evaluation.evaluator_family
            try:
                method = registry.require(family)
            except UnknownMethodError:
                # An evaluator not loaded here (e.g. the esmfold2_full alias) is registered
                # from the snapshot plugin that declares it.
                provider, package = _declaring_plugin(source_root, family)
                providers.append(provider)
                packages.append(package)
                continue
            if method.provider.kind != "builtin":
                providers.append(method.provider.provider)
                if method.provider.plugin_package:
                    packages.append(method.provider.plugin_package)
    paths = [str(source_root)] + [str(source_root / "plugins" / p / "src") for p in dict.fromkeys(packages)]
    for path in paths[1:]:
        if not Path(path).is_dir():
            raise PrepareError(f"plugin source missing from snapshot: {path}")
    return {"TREX_BACKEND_PLUGINS": ",".join(dict.fromkeys(providers)), "TREX_DISABLE_ENTRYPOINT_BACKENDS": "1",
            "PYTHONPATH": os.pathsep.join(paths), "TREX_REPO_ROOT": str(source_root)}


def write_installation_profile(run: Path, source: Path, values: dict) -> Path:
    """Freeze the evaluated installation values (launch-time expansion cannot drift)."""
    shutil.copy2(source, run / "installation.source.env")
    path = run / FILES["installation_profile"]
    lines = [f"# Evaluated installation profile from {source} (SHA256 {file_sha256(source)}; original copied to",
             "# installation.source.env). Absolute values only; written by `trex prepare`."]
    lines += [f"{key}={shlex.quote(value)}" for key, value in sorted(values.items())]
    path.write_text("\n".join(lines) + "\n")
    return path


def write_runtime_profile(run: Path, prepared: dict) -> Path:
    path = run / FILES["runtime_profile"]
    lines = ["# trex prepare: run profile (sourced by launch.sbatch and `trex design --profile`).",
             "# Hash-bound in run_manifest.json; edit nothing here, prepare a new run instead.",
             "set -a", f"source {shlex.quote(str(run / FILES['installation_profile']))}"]
    lines += [f"{key}={shlex.quote(str(value))}" for key, value in sorted(prepared.items())]
    lines += ["set +a", ""]
    path.write_text("\n".join(lines))
    return path


def write_run_campaign(defn: Definition, run: Path, *, source_root: Path, launch: Launch, families: list,
                       claude_binary: str, executable_paths: dict | None = None) -> Path:
    import yaml
    raw = json.loads(json.dumps(defn.raw))  # plain copy
    raw["name"] = f"{raw['name']}-{run.name}"
    raw["target"]["constraint"] = str(run / FILES["target_constraint"])
    raw["target"]["pdb"] = str(defn.target_pdb)
    if defn.campaign.target.mouse:
        raw['target']['mouse'] = dict(defn.campaign.target.mouse)
    if defn.campaign.target.geometry:
        raw['target']['geometry'] = dict(defn.campaign.target.geometry)
    if defn.campaign.target.msa:
        import hashlib
        from .campaign.target_assets import resolved_msa
        inputs = resolved_msa(defn.campaign.target, defn.target_pdb, defn.constraint.chain_ids)
        raw['target']['msa'] = {entry['authored_chain']: {
            'unpaired': str(run / 'native_inputs/target_msa' / hashlib.sha256(seq.encode()).hexdigest() / 'non_pairing.a3m'),
            'paired': str(run / 'native_inputs/target_msa' / hashlib.sha256(seq.encode()).hexdigest() / 'pairing.a3m')}
            for seq, entry in inputs.items()}
        for seq, entry in inputs.items():
            raw['target']['msa'][entry['authored_chain']]['pxdesign_msa_mode'] = entry['pxdesign_msa_mode']
            if 'pxdesign_unpaired' in entry['files']:
                raw['target']['msa'][entry['authored_chain']]['pxdesign_unpaired'] = str(
                    run / 'native_inputs/target_msa' / hashlib.sha256(seq.encode()).hexdigest() / 'pxdesign/non_pairing.a3m')
    raw["run"] = {"archive_root": str(run / "archive"), "max_wall_hours": launch.max_wall_h, "seed": launch.seed,
                  "worker_gpus": list(launch.worker_gpus), "llm_gpu": launch.llm_gpu,
                  # Declared only for a run that reserves a GPU for a served model, so the campaign file
                  # states the SU/GPU-h denominator instead of leaving it to the default formula.
                  **({} if launch.llm_gpu is None else {"charged_worker_gpus": len(launch.worker_gpus)}),
                  "enabled_families": families}
    raw["llm"] = {**raw["llm"], "binary": claude_binary}
    if "resolved_parts" in defn.template:
        context_path = run / "target_context.json"
        shutil.copy2(defn.context_path, context_path)
        context = json.loads(context_path.read_text())
        mouse_binding = defn.template.get('target', {}).get('mouse')
        if mouse_binding:
            from .observations.mouse import diagnostic_binding
            context['diagnostics'] = {**context.get('diagnostics', {}),
                                      **diagnostic_binding(mouse_binding, context['target'])}
            context.setdefault('objectives', {}).setdefault('assay_conditions', {})['cross_species'] = {
                'reference_species': mouse_binding['reference_species'],
                'species': mouse_binding['target_profile']['species'],
                'endpoint_pH': mouse_binding['endpoint_pH'], 'measurement_status': 'unmeasured'}
        if defn.campaign.target.ph:
            from .campaign.target_assets import bind_ph_context
            bind_ph_context(context, defn.campaign.target.ph)
        if mouse_binding or defn.campaign.target.ph:
            atomic_json(context_path, context)
        map_path = run / "target_residue_map.tsv"
        shutil.copy2(defn.residue_map, map_path)
        raw["target"]["residue_map"] = str(map_path)
        if raw["target"].get("asset_root"):
            raw["target"]["asset_root"] = str(defn.package_root)
    else:
        try:
            context_path = source_root / defn.context_path.relative_to(REPO_ROOT)
        except ValueError:
            # Authoring helpers may write a per-campaign context outside the
            # checkout. Freeze those bytes like the generic target path does.
            context_path = run / FILES["target_context"]
            shutil.copy2(defn.context_path, context_path)
    raw["memory"] = {**raw.get("memory", {}), "target_context_path": str(context_path)}
    raw["execution"] = {**raw["execution"], "tranche_config_path": str(run / FILES["controller_config"])}
    raw["backends"] = {**raw.get("backends", {}), "repo_root": str(source_root)}
    for field, path_text in (executable_paths or {}).items():
        if field != 'claude_binary':
            raw['backends'][field] = path_text
    path = run / FILES["campaign"]
    header = (f"# Run-specific copy of {defn.yaml_path.name} written by `trex prepare` "
              f"(source SHA256 {defn.yaml_sha256}).\n# Resolved launch values and origins are recorded in run_manifest.\n")
    path.write_text(header + yaml.safe_dump(raw, sort_keys=False))
    from .campaign.config import ConfigError, parse_campaign
    try:
        parse_campaign(path)
    except ConfigError as exc:
        raise PrepareError(f"run campaign file invalid: {exc}") from None
    return path


def bind_runtime_executables(defn, run, installation_env):
    """Resolve PATH once and bind the actual files; missing installs stay explicit.

    Drafts can be inspected without installed tools. Approval requires the bound
    executables; changing a missing/changed installation requires fresh prepare.
    """
    declarations = {
        'foldseek_binary': (defn.campaign.backends.foldseek_binary or
                            installation_env.get('TREX_FOLDSEEK_BIN') or 'foldseek'),
        'mmseqs_binary': (defn.campaign.backends.mmseqs_binary or
                          installation_env.get('TREX_MMSEQS_BIN') or 'mmseqs'),
    }
    if defn.campaign.llm.model.startswith('claude-cli/'):
        declarations['claude_binary'] = (defn.campaign.llm.binary if defn.campaign.llm.binary != 'claude'
                                         else installation_env.get('TREX_CLAUDE_BINARY', 'claude'))
    resolved, records = {}, {}
    for key, declaration in declarations.items():
        found = shutil.which(str(declaration), path=installation_env.get('PATH', os.environ.get('PATH', '')))
        if found:
            # Installer-owned symlinks (notably Claude's) may retarget while a
            # job waits. Pin the versioned target, retaining its byte check.
            path = Path(found).resolve(strict=True)
            resolved[key] = str(path)
            records[key] = {**_ref(path), 'status': 'bound', 'declared': str(declaration)}
            if key == 'claude_binary':
                try:
                    version = subprocess.run([str(path), '--version'], capture_output=True,
                        text=True, timeout=5, env={**os.environ, 'DISABLE_AUTOUPDATER': '1',
                                                 'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1'})
                    records[key]['version'] = (version.stdout.strip()[:256]
                                               if version.returncode == 0 else None)
                except (OSError, subprocess.TimeoutExpired):
                    records[key]['version'] = None
        else:
            records[key] = {'status': 'unavailable', 'declared': str(declaration)}
    atomic_json(run / FILES['executables'], {'schema': 'trex.runtime-executables.v1', 'executables': records})
    return resolved


def check_runtime_executables(run, *, required, names=None):
    records = _json(run / FILES['executables'])['executables']
    for name, ref in records.items():
        if names is not None and name not in names:
            continue
        if ref['status'] != 'bound':
            if required:
                raise ValueError(f'Runtime executable was unavailable at prepare: {name}; prepare again after installation')
            continue
        path = Path(ref['path'])
        if not path.is_absolute() or not os.access(path, os.X_OK) or file_sha256(path) != ref['sha256']:
            raise ValueError(f'Bound runtime executable changed: {name}')


def _slurm_time(hours: float) -> str:
    minutes = int(math.ceil(hours * 60))
    return f"{minutes // 1440}-{(minutes % 1440) // 60:02d}:{minutes % 60:02d}:00"


def _sbatch_header(run: Path, launch: Launch, *, name: str, hours: float, log: str,
                   serving_gpu: bool = True) -> list:
    """``serving_gpu=False`` (the POST drain, no LLM call) requests the worker GPUs only."""
    return ["#!/bin/bash", f"#SBATCH --job-name={name}", f"#SBATCH --account={launch.account}",
            f"#SBATCH --partition={launch.partition}", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
            f"#SBATCH --gres=gpu:{launch.gpu_type}:"
            f"{len(launch.worker_gpus) + (serving_gpu and launch.llm_gpu is not None)}",
            f"#SBATCH --cpus-per-task={launch.cpus_per_task}", f"#SBATCH --mem={launch.mem_gb}G",
            f"#SBATCH --time={_slurm_time(hours)}", f"#SBATCH --output={run}/logs/{log}-%j.log",
            f"#SBATCH --chdir={run}", "set -euo pipefail"]


#: The AF_UNIX `sun_path` field holds 108 bytes including the NUL, so a
#: usable socket path is at most 107 bytes.
SUN_PATH_MAX_BYTES = 107
#: `torch_shm_manager` appends exactly this much to `$TMPDIR`:
#: `/torch-shm-dir-` (15) + 6 random characters + `/manager.sock` (13).
TORCH_SHM_SUFFIX_BYTES = 34
#: So a `TMPDIR` of this length still works and one byte more does not; measurement
#: agrees exactly (73 bytes pass, 74 fail, on any filesystem). **No margin is taken**: both
#: components are exactly known rather than estimated, and a guessed margin would refuse
#: run roots that work.
TMPDIR_MAX_LENGTH = SUN_PATH_MAX_BYTES - TORCH_SHM_SUFFIX_BYTES


def tmpdir_too_long(tmpdir) -> str | None:
    """Why this ``TMPDIR`` would hang PXDesign, or ``None``.

    `protenix/data/data_pipeline.py:33` calls
    `torch.multiprocessing.set_sharing_strategy("file_system")` unconditionally at
    import, and PXDesign imports Protenix, so `torch_shm_manager` builds
    `$TMPDIR/torch-shm-dir-XXXXXX/manager.sock`. Over the `sun_path` cap the bind
    returns EINVAL on the `Queue._feed` daemon thread, whose handler only prints a
    traceback: the DataLoader parent then waits forever, and `pxdesign.json`'s
    `hard_ceiling_seconds: 86400` lets the hang hold a GPU for 24 h.

    A short `TMPDIR` in the installation profile avoids the hang. This check enforces
    the length and fails closed before any GPU time is reserved.
    """
    path = str(tmpdir or "")
    if len(path) <= TMPDIR_MAX_LENGTH:
        return None
    return (f"TMPDIR is {len(path)} characters, over the {TMPDIR_MAX_LENGTH}-character "
            f"limit ({SUN_PATH_MAX_BYTES}-byte AF_UNIX sun_path cap minus the "
            f"{TORCH_SHM_SUFFIX_BYTES} bytes torch_shm_manager appends as "
            f"/torch-shm-dir-XXXXXX/manager.sock). PXDesign imports Protenix, which sets "
            f"the file_system sharing strategy at import, so this hangs a GPU worker for "
            f"the full 24 h hard ceiling instead of crashing. Set a short TMPDIR "
            f"in the installation profile. Offending path: {path}")


def _claude_proxy_lines() -> list:
    """The site's Claude CLI proxy module, named by the installation profile.

    A site whose compute nodes reach api.anthropic.com only through an environment module
    sets TREX_CLAUDE_PROXY_MODULE (e.g. ``proxy/default``); other sites set nothing and load nothing."""
    return ['if [[ -n "${TREX_CLAUDE_PROXY_MODULE:-}" ]]; then',
            '  command -v module >/dev/null 2>&1 || { [[ ! -r /etc/profile.d/modules.sh ]] || '
            'source /etc/profile.d/modules.sh; }',
            '  command -v module >/dev/null 2>&1 || { echo "[FATAL] TREX_CLAUDE_PROXY_MODULE is set but the '
            'environment-module command is unavailable" >&2; exit 4; }',
            '  module load "$TREX_CLAUDE_PROXY_MODULE"',
            'fi']


def _run_environment_lines(run: Path, python: str, *, claude_proxy: bool = False,
                           allocation_entry: bool = False) -> list:
    """Shared batch prelude: run profile, scratch inside the run; for a Claude CLI launch
    (``claude_proxy``) the installation profile's proxy module."""
    return [f"RUN={shlex.quote(str(run))}", f"PY={shlex.quote(python)}",
            '# Match verification: caller policy cannot override the frozen run.',
            'for name in ${!TREX_@}; do [[ "$name" == TREX_CLAUDE_TOKEN_FILE ]] || unset "$name"; done',
            'unset PYTHONPATH',
            '# Some environment-module hooks read PS1 even in a noninteractive Slurm shell.',
            'export PS1="${PS1:-}"',
            "export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1",
            'mkdir -p "$RUN/tmp" "$RUN/logs"',
            *(['PYTHONPATH="$RUN/source" "$PY" -m trex.execution.allocation_entry --archive-root "$RUN/archive"']
              if allocation_entry else []),
            'export TMPDIR="$RUN/tmp"',
            'set -a; source "$RUN/runtime.env"; set +a',
            # The installation profile may override TMPDIR above, so this is
            # the effective value. Fail in seconds rather than hang a GPU for 24 h.
            f'[[ "${{#TMPDIR}}" -le {TMPDIR_MAX_LENGTH} ]] || {{ echo "[FATAL] TMPDIR is '
            f'${{#TMPDIR}} characters, over the {TMPDIR_MAX_LENGTH}-character limit '
            f'({SUN_PATH_MAX_BYTES}-byte AF_UNIX sun_path cap minus the '
            f'{TORCH_SHM_SUFFIX_BYTES} bytes torch_shm_manager appends); PXDesign would '
            f'hang a GPU for its 24 h ceiling. Set a short TMPDIR in the '
            f'installation profile. TMPDIR=$TMPDIR" >&2; exit 4; }}',
            *(_claude_proxy_lines() if claude_proxy else []),
            'if [[ -n "${TREX_CLAUDE_TOKEN_FILE:-}" ]]; then',
            '  source "$RUN/source/scripts/claude_token_file.sh"; trex_load_claude_token_file "$TREX_CLAUDE_TOKEN_FILE"',
            "fi",
            f'[[ "$(nvidia-smi -L | wc -l)" -ge 1 ]] || {{ echo "[FATAL] no GPU visible" >&2; exit 4; }}',
            'cd "$RUN/source"']


RESTART_BEGIN = "# >>> controller restart loop"
RESTART_END = "# <<< controller restart loop"


def controller_restart_lines(max_wall_h: float, *, owned_local_server: bool = False) -> list:
    """Run the controller under a bounded restart loop (for schedulers with JobRequeue=0).

    Restart only after a crash: exit 1 (uncaught exception) or 2 (OSError/ValueError reported
    by the CLI), or a signal death without a stop signal (137 SIGKILL, e.g. the kernel OOM
    killer; 139 SIGSEGV). An LLM authentication/context health stop does not end the controller
    (planning pauses and is retried), so its records do not block a restart after a crash.
    A signal death skips the controller's cleanup;
    restart recovery fences surviving workers, but a run that owns a local LLM server
    (``owned_local_server``: llm.server) is not restarted after one, because the orphaned
    server keeps its port and every restart would fail at the port check. Exit 0 is an
    intentional end (wall reached, stop-generation and drain complete, provider attempts
    exhausted, SIGTERM/SIGINT salvage); any other code is not restarted. At most
    CONTROLLER_MAX_RESTARTS restarts, CONTROLLER_RESTART_BACKOFF_S apart, and only while more
    than CONTROLLER_RESTART_MIN_LEFT_S of the allocation remain; a controller that ran for at
    least CONTROLLER_RESTART_RESET_S before crashing starts a fresh count, so a long allocation
    is not ended by crashes hours apart. A restart resumes the same
    archive (verify-run first) and is capped at the original allocation end. Every decision
    is appended to $RUN/logs/controller_restarts.log.
    """
    wall_s = int(math.ceil(max_wall_h * 60)) * 60
    crash_codes = (1, 2) if owned_local_server else (1, 2, 137, 139)
    not_crash = " && ".join(f'"$rc" != {code}' for code in crash_codes)
    return [
        RESTART_BEGIN,
        'CONTROLLER_MAX_RESTARTS="${CONTROLLER_MAX_RESTARTS:-5}"',
        'CONTROLLER_RESTART_BACKOFF_S="${CONTROLLER_RESTART_BACKOFF_S:-120}"',
        'CONTROLLER_RESTART_MIN_LEFT_S="${CONTROLLER_RESTART_MIN_LEFT_S:-1200}"',
        'CONTROLLER_RESTART_RESET_S="${CONTROLLER_RESTART_RESET_S:-3600}"',
        f'JOB_END_EPOCH="${{SLURM_JOB_END_TIME:-$(( ${{SLURM_JOB_START_TIME:-$(date +%s)}} + {wall_s} ))}}"',
        'RESTART_LOG="$RUN/logs/controller_restarts.log"',
        'STOP_SIGNAL=""; CHILD=""',
        """trap 'STOP_SIGNAL=TERM; [[ -n "$CHILD" ]] && kill -TERM "$CHILD" 2>/dev/null || true' TERM""",
        """trap 'STOP_SIGNAL=INT; [[ -n "$CHILD" ]] && kill -INT "$CHILD" 2>/dev/null || true' INT""",
        '_restart_log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job=${SLURM_JOB_ID:-none} $*" '
        '| tee -a "$RESTART_LOG" >&2; }',
        "restarts=0",
        "while true; do",
        # A failed launch verification is logged before the job ends (under set -e it would end
        # the job silently). Bash runs the trap only after a foreground command returns, so
        # a stop signal delivered during verification is checked before a controller starts.
        '  "$PY" -m trex.cli verify-run --run "$RUN" --stage launch && verify_rc=0 || verify_rc=$?',
        '  if [[ -n "$STOP_SIGNAL" ]]; then _restart_log "SIG$STOP_SIGNAL during launch verification; '
        'controller not started"; exit "${rc:-0}"; fi',
        '  if [[ "$verify_rc" != 0 ]]; then _restart_log "launch verification failed (exit $verify_rc); '
        'controller not started"; exit 2; fi',
        "  started=$(date +%s)",
        '  "$PY" -m trex.cli design "$RUN/campaign.yaml" --profile "$RUN/runtime.env" &',
        "  CHILD=$!",
        "  while true; do",
        '    wait "$CHILD" && rc=0 || rc=$?',
        '    kill -0 "$CHILD" 2>/dev/null || break',
        "  done",
        '  CHILD=""',
        '  if [[ -n "$STOP_SIGNAL" ]]; then _restart_log "controller exit $rc after SIG$STOP_SIGNAL; not restarted"; '
        'exit "$rc"; fi',
        '  if [[ "$rc" == 0 ]]; then _restart_log "controller exit 0 (intentional end); job done"; exit 0; fi',
        '  if [[ "$rc" == 3 ]]; then',
        '    reason=$(grep -o \'"reason": "[^"]*"\' "$RUN/archive/context_integrity_stop.json" 2>/dev/null '
        '| head -n 1 | cut -d\'"\' -f4 || true)',
        '    _restart_log "controller exit 3: planning stopped: ${reason:-see the controller log}; '
        'not restarted (not a crash code)"; exit 3',
        "  fi",
        *(['  if [[ "$rc" == 137 || "$rc" == 139 ]]; then _restart_log "controller signal death exit $rc with an '
           'owned local LLM server; not restarted (the orphaned server keeps its port)"; exit "$rc"; fi']
          if owned_local_server else []),
        f'  if [[ {not_crash} ]]; then _restart_log "controller exit $rc is not a crash code; '
        'not restarted"; exit "$rc"; fi',
        "  left=$(( JOB_END_EPOCH - $(date +%s) ))",
        '  if (( $(date +%s) - started >= CONTROLLER_RESTART_RESET_S && restarts > 0 )); then',
        '    _restart_log "controller ran $(( $(date +%s) - started ))s before this crash; restart count reset"; restarts=0',
        "  fi",
        "  if (( restarts >= CONTROLLER_MAX_RESTARTS )); then",
        '    _restart_log "controller crash exit $rc; restart limit $CONTROLLER_MAX_RESTARTS reached"; exit "$rc"',
        "  fi",
        "  if (( left <= CONTROLLER_RESTART_MIN_LEFT_S + CONTROLLER_RESTART_BACKOFF_S )); then",
        '    _restart_log "controller crash exit $rc; ${left}s of the allocation left; not restarted"; exit "$rc"',
        "  fi",
        "  restarts=$(( restarts + 1 ))",
        '  _restart_log "controller crash exit $rc; restart $restarts/$CONTROLLER_MAX_RESTARTS after '
        '${CONTROLLER_RESTART_BACKOFF_S}s (${left}s of the allocation left)"',
        '  sleep "$CONTROLLER_RESTART_BACKOFF_S" & CHILD=$!',
        '  wait "$CHILD" || true',
        '  CHILD=""',
        '  if [[ -n "$STOP_SIGNAL" ]]; then _restart_log "SIG$STOP_SIGNAL during restart backoff; not restarted"; '
        'exit "$rc"; fi',
        '  export TREX_ALLOCATION_DEADLINE_EPOCH="$JOB_END_EPOCH"  # a restart never outlives the allocation',
        "done",
        RESTART_END,
    ]


def write_launch_scripts(run: Path, launch: Launch, *, python: str, foldseek: str | None, dry_run: bool,
                         target_neutral: bool = False,
                         claude_proxy: bool = False, allocation_cutoff: bool = False,
                         af2_compilation_cache: bool = False, owned_local_server: bool = False) -> dict:
    """Results are exported from the archive with ``trex export``; no export script is written.
    ``claude_proxy``: the run's LLM is the Claude CLI, so the launch loads the installation
    profile's TREX_CLAUDE_PROXY_MODULE when set; POST scripts make no LLM call.
    ``owned_local_server``: the run starts its own local LLM server (llm.server), so the
    restart loop does not restart a controller signal death (``controller_restart_lines``)."""
    out = {}
    job_prefix = "trex" if target_neutral else "trex-frame"
    launch_lines = _sbatch_header(run, launch, name=f"{job_prefix}-{run.name}"[:64], hours=launch.max_wall_h,
                                  log="controller")
    launch_lines += ["# Bounded production launch (written by `trex prepare`; never submitted by it).",
                     "# Runs requesting certification require approval.json; ordinary prepared runs do not.",
                     *_run_environment_lines(run, python, claude_proxy=claude_proxy, allocation_entry=allocation_cutoff),
                     *([f'export TREX_AF2_COMPILATION_CACHE_DIR={shlex.quote(str(run / "archive" / "af2_compilation_cache"))}']
                       if af2_compilation_cache else []),
                     *controller_restart_lines(launch.max_wall_h, owned_local_server=owned_local_server), ""]
    (run / FILES["launch"]).write_text("\n".join(launch_lines))
    drain_hours = max(1.0, min(launch.max_wall_h, 12.0))
    drain_lines = _sbatch_header(run, launch, name=f"{job_prefix}-post-{run.name}"[:64], hours=drain_hours,
                                 log="post_drain", serving_gpu=False)
    # The POST allocation holds only the worker GPUs, so its logical indices are 0..n-1.
    drain_gpus = ",".join(str(index) for index in range(len(launch.worker_gpus)))
    drain_lines += ["# POST: stop new generation, then drain admitted canonical L before export.",
                    "# Allocation/time are an operator choice for the POST job; adjust with sbatch options.",
                    *_run_environment_lines(run, python),
                    # The POST drain check excludes the Claude binary (no LLM call).
                    '"$PY" -m trex.cli verify-run --run "$RUN" --stage drain',
                    '"$PY" scripts/tranche_operator.py --archive-root "$RUN/archive" stop-generation '
                    '--note "POST drain before export"',
                    f'exec "$PY" -m trex.cli drain --run "$RUN" --worker-gpus '
                    f'{drain_gpus} --max-wall-h {drain_hours}', ""]
    if allocation_cutoff:
        drain_lines = ["#!/bin/bash", "set -euo pipefail",
                       "echo 'No separate POST GPU drain is authorized; resume the same campaign or use CPU readout.' >&2",
                       "exit 2", ""]
    (run / FILES["post_drain"]).write_text("\n".join(drain_lines))
    for key in ("launch", "post_drain"):
        (run / FILES[key]).chmod(0o750)
        out[key] = _ref(run / FILES[key])
    return out


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def _run_directory(run_id: str, *, runs_root: Path | None, run_root: Path | None, dry_run: bool,
                   production_root: Path | None = None) -> Path:
    if not RUN_ID.fullmatch(run_id or ""):
        raise PrepareError("--run-id must be 3-96 characters [A-Za-z0-9_.-]")
    if run_root is not None:
        run = Path(run_root).expanduser().resolve()
        if run.name != run_id:
            raise PrepareError("--run-root must end in the run ID")
    elif runs_root is not None:
        run = Path(runs_root).expanduser().resolve() / run_id
    else:
        raise PrepareError("prepare requires --runs-root or --run-root (no built-in run location)")
    allowed_root = Path(production_root).expanduser().resolve() if production_root is not None else None
    if not dry_run and run.parent != allowed_root:
        raise PrepareError(f"production runs live under {allowed_root or 'the campaign run.archive_root'}"
                           "/<run-id> (campaign run.archive_root); use --dry-run for a scratch preparation")
    if run.exists():
        raise PrepareError(f"run directory already exists (never overwritten): {run}")
    return run


def observations_need_methods_runtime(registry, observations) -> bool:
    """Whether a configured observation evaluates through a plugin method (methods_runtime).

    An evaluator family not loaded here (e.g. esmfold2_full without its plugin)
    needs methods_runtime; it is never an
    UnknownMethodError at prepare. ``plugin_environment`` registers it from the
    snapshot plugin that declares it (or fails with a PrepareError naming the missing
    plugin). First-party observation workers need none."""
    def plugin(family):
        spec = registry.get(family)
        return spec is None or spec.provider.kind != "builtin"
    return any(plugin(registry.observations[pid].evaluation.evaluator_family)
               for pid in observations
               if pid in registry.observations
               and registry.observations[pid].evaluation.execution_family not in
                   {"observation_boltz2", "observation_protenix", "observation_af2", None})


def prepare(args) -> int:
    """``trex prepare``: see the module docstring."""
    from .schemas import to_jsonable
    started = time.time()
    defn = load_definition(args.config)
    if not (args.run_root or args.runs_root):
        # No built-in (personal) run location for any template.
        raise PrepareError("prepare requires --runs-root or --run-root (no built-in run location)")
    run = _run_directory(args.run_id, runs_root=args.runs_root, run_root=args.run_root, dry_run=args.dry_run,
                         production_root=defn.campaign.run.archive_root)
    from .campaign.definition_resolution import launch_values
    resolved_launch, launch_origins = launch_values(defn, args)
    launch = parse_launch(**resolved_launch)
    target = check_target(defn)
    certified = getattr(args, "certify", True)  # Python callers that set no `certify` keep the certified contract
    registry = load_registry(args.receipts, defn, require_qualification=certified)
    installation = Path(args.installation_profile).expanduser().resolve()
    installation_env = evaluate_profile(installation)
    forbidden = sorted(key for key in installation_env if
                       key in PREPARED_ENV | _execution_env_keys() | UNAUTHORED_POLICY_ENV
                       or key.startswith(UNAUTHORED_POLICY_PREFIXES))
    if forbidden:
        raise PrepareError(f"installation profile sets run-owned variables {forbidden}")
    # The effective TMPDIR is the installation profile's when it sets one
    # (`runtime.env` is sourced under `set -a` after the run prelude exports
    # `$RUN/tmp`), otherwise `$RUN/tmp`. Refuse before the run root is created, so no
    # GPU time is ever reserved for a campaign that would hang PXDesign.
    reason = tmpdir_too_long(installation_env.get("TMPDIR") or f"{run}/tmp")
    if reason:
        raise PrepareError(reason)
    template_tc = defn.template["tranche_controller"]
    L_cap = float(args.l_attempt_cap_s if args.l_attempt_cap_s is not None
                  else _decision_value(template_tc["canonical_evaluation_attempt_cap_s"]))
    _number(L_cap, "canonical_evaluation_attempt_cap_s")
    check_checkout(REPO_ROOT, allow_dirty=args.allow_dirty_checkout)
    run.mkdir(parents=True)
    (run / "logs").mkdir()  # Slurm opens its output file before launch.sbatch runs.
    report = {"schema": REPORT_SCHEMA, "run": str(run), "status": "failed", "fatal": [], "blockers": [],
              "dry_run": bool(args.dry_run)}
    try:
        source_root = run / "source"
        source_manifest = snapshot_source(REPO_ROOT, source_root, allow_dirty=args.allow_dirty_checkout)
        atomic_json(run / FILES["source_manifest"], source_manifest)
        from .execution.production import RUNTIME_SOURCE_PROFILE, source_files
        closure = source_files(source_root)
        if closure != source_files(REPO_ROOT):
            raise PrepareError("snapshot runtime closure differs from the checkout (changed during copy)")
        atomic_json(run / FILES["runtime_closure"], {"profile": RUNTIME_SOURCE_PROFILE, "files": closure})
        if defn.template.get("configuration_authority") == "campaign_yaml_v1":
            atomic_json(run / FILES["resolved_definition"], {
                "campaign_yaml_sha256": defn.yaml_sha256, "template_sha256": defn.template_sha256,
                "template": defn.template, "launch": launch.as_dict(), "launch_sources": launch_origins})
        if certified:
            evaluator = check_evaluator(registry.get("evaluator"), defn, source_root=source_root, canonical_evaluation_attempt_cap_s=L_cap)
        else:
            from .af2_observation import evaluator_provenance
            from .af2_protocol import effective_refilter_protocol
            from .observations.evaluation import evaluator_profile
            from .campaign.runtime.paths import RuntimePaths
            paths = RuntimePaths.from_environment({**installation_env, **defn.campaign.backends.environment()})
            settings = effective_refilter_protocol(defn.campaign.execution.af2_protocol)
            from .af2_models import evaluator_weight_models
            provenance = evaluator_provenance(paths.community_models_root, paths.af2_data_dir, evaluator_weight_models(
                defn.campaign.execution.canonical_observation_profile, settings["model_names"]))
            evaluator = {"report": None, "runtime_wall_seconds": None, "profile": evaluator_profile({
                "evaluator_provenance": provenance, "scoring_protocol": settings,
                "observation_profile": defn.campaign.execution.canonical_observation_profile})}

        target_profile = build_target_profile(defn)
        atomic_json(run / FILES["target_profile"], target_profile)
        constraint = to_jsonable(defn.constraint)
        atomic_json(run / FILES["target_constraint"], constraint)
        from .campaign.target_assets import bind_registry, bind_observation_qualifications
        registry, target_asset_files, target_msa = bind_registry(defn, registry, run, require_qualification=certified)
        mouse_binding = defn.template.get('target', {}).get('mouse')
        if mouse_binding:
            target_asset_files.update({'target_mouse:' + key: ref for key, ref in mouse_binding['files'].items()})
        geometry_binding = defn.template.get('target', {}).get('geometry')
        if geometry_binding:
            target_asset_files.update({'target_geometry:' + key: ref for key, ref in geometry_binding['files'].items()})
        if certified:
            registry, observation_binding_files = bind_observation_qualifications(
                defn, registry, run, target_profile=target_profile, evaluator=evaluator['profile'])
        else:
            observation_binding_files = {}
        target_asset_files.update(observation_binding_files)
        rows = select_methods(defn, registry, target_profile=target_profile, evaluator=evaluator,
                              source_root=source_root, require_qualification=certified)
        report["selection"] = {"methods": rows}
        report["evaluator"] = {"report": evaluator["report"], "evaluator_profile_sha256": digest(evaluator["profile"]),
                               "target_profile_sha256": digest(target_profile)}
        require_selection(rows, tuple(args.require_method or ()))
        proton, proton_reason = select_proton(defn, registry, rows, launch=launch, total_gpu_h=launch.worker_budget_gpu_h)
        observations, observation_status = select_observations(defn, registry, rows, target_profile=target_profile,
                                                               evaluator=evaluator, canonical_evaluation_attempt_cap_s=L_cap,
                                                               require_qualification=certified)
        selected = [f for f, r in rows.items() if r["status"] == "selected"]
        plugin_selected = any(defn.methods[f]["provider"] != "builtin" and f != "proton_pottsmpnn_redesign"
                              for f in selected)
        prepared_env = plugin_environment(defn, rows, observation_status, source_root)
        prepared_env["TREX_CONTROLLER_PYTHON"] = args.python
        native_config_files = dict(target_asset_files)
        complexa_selected = [family for family in selected if family.startswith("complexa_")]
        if complexa_selected:
            from .backends.complexa_target import CONFIG_ENV, prepare_config
            from .campaign.runtime.paths import RuntimePaths
            paths = RuntimePaths.from_environment({**installation_env, **defn.campaign.backends.environment()})
            native = prepare_config(repo=paths.complexa_repo, destination=run / "native_inputs/complexa",
                                    constraint=defn.constraint, constraint_path=run / FILES["target_constraint"],
                                    pdb=defn.target_pdb, length_request=defn.campaign.execution.binder_length_request,
                                    families=complexa_selected)
            prepared_env[CONFIG_ENV] = str(native["directory"])
            native_config_files.update({"native_complexa:" + str(p.relative_to(run)): _ref(p) for p in native["files"]})
        from .methods.registry import MethodRegistry
        plugin_observation = observations_need_methods_runtime(MethodRegistry.discover(), observations)
        if plugin_selected or plugin_observation:
            if "methods_runtime" not in registry:
                raise PrepareError("plugin methods/observations selected but the registry lacks methods_runtime")
        if "methods_runtime" in registry:
            shutil.copy2(registry["methods_runtime"]["path"], run / FILES["methods_runtime"])
            if file_sha256(run / FILES["methods_runtime"]) != registry["methods_runtime"]["sha256"]:
                raise PrepareError("methods runtime copy differs from its registry SHA256")
            prepared_env["TREX_METHODS_RUNTIME"] = str(run / FILES["methods_runtime"])
        write_installation_profile(run, installation, installation_env)
        write_runtime_profile(run, prepared_env)
        from .evaluation_policy import resolve as resolve_evaluation_policy
        selected_evaluation_policy = resolve_evaluation_policy(template_tc['observation_profile'],
                                                              defn.campaign.execution.strict_thresholds)
        from .execution_example_config import execution_example_counts
        from .backends.af2 import canonical_evaluation_seed
        tc = {"schema": template_tc["schema"], "mode": template_tc["mode"], "total_gpu_h": launch.worker_budget_gpu_h,
              "execution_example_counts": execution_example_counts(defn.campaign.execution.execution_example_counts),
              "lease_overrun_policy": defn.campaign.execution.lease_overrun_policy,
              **({"evaluation_tail_policy": "supervisor"}
                 if defn.campaign.execution.evaluation_tail_policy == "supervisor" else {}),
              **({"evaluation_reservation": "measured"}
                 if defn.campaign.execution.evaluation_reservation == "measured" else {}),
              "evaluator_canary": (defn.campaign.execution.evaluator_canary
                  if defn.campaign.execution.evaluator_canary is not None else
                  template_tc.get('evaluator_canary', {'min_interval_s':max(600., L_cap), 'max_per_outage':None})),
              "resolved_evaluation_policy": selected_evaluation_policy.document(),
              "completion_policy": "allocation_cutoff",
              "canonical_evaluation_attempt_cap_s": L_cap, "observation_profile": template_tc["observation_profile"],
              **canonical_evaluation_seed(template_tc["observation_profile"], launch.seed),
              "evaluation_tranche_size": defn.campaign.execution.evaluation_tranche_size,
              "target_profile": target_profile, "evaluator_profile": evaluator["profile"],
              "evaluator_qualification_report": evaluator["report"]["path"] if evaluator["report"] else None,
              "target_constraint_sha256": digest(constraint),
              "evaluator_outage_consecutive_failures":
                  _decision_value(template_tc["evaluator_outage_consecutive_failures"]),
              "campaign": {
                  **{key:getattr(defn.campaign.execution,key) for key in
                     ("context_profile", "output_profile", "reference_profile",
                      "assessment_profile")},
                  "capabilities": {f: r["capability"] for f, r in rows.items() if r["status"] == "selected"},
                  "disabled_methods": {f: "not selected by trex prepare: " + r["reason"]
                                       for f, r in rows.items() if r["status"] != "selected"},
                  "observation_protocols": observations,
                  "provider_limits": {"max_attempts": launch.provider_max_attempts,
                                      "max_output_tokens_per_call": template_tc["provider_limits"]["max_output_tokens_per_call"],
                                      "max_prompt_bytes": template_tc["provider_limits"]["max_prompt_bytes"]}}}
        if not certified:
            tc["require_qualification"] = False
            if registry.get("evaluator_canary_input") is not None:
                tc["evaluator_canary_input"] = registry["evaluator_canary_input"]
        geometry_review = select_geometry_review(defn)
        if geometry_review is not None:
            tc["campaign"]["geometry_review"] = geometry_review
        if defn.campaign.llm.max_cost_usd is not None:
            tc["campaign"]["provider_limits"]["max_cost_usd"] = defn.campaign.llm.max_cost_usd
        if defn.campaign.execution.automatic_observation is not None:
            automatic = dict(defn.campaign.execution.automatic_observation)
            if automatic.get("max_gpu_fraction") is None:
                # A new campaign that opts in states its automatic-observation
                # cap (0.15 of allocated worker GPU-h); archives that recorded null stay readable.
                # Off (absent or null) is the default and needs no cap.
                raise PrepareError("execution.automatic_observation.max_gpu_fraction must be a number in (0, 1] "
                                   "for a new campaign (the decided cap is 0.15)")
            tc['automatic_observation'] = automatic
        if proton is not None:
            tc["proton"] = proton
        if not tc["campaign"]["disabled_methods"]:
            tc["campaign"].pop("disabled_methods")
        from .llm.profiles import PROFILES
        llm_profile = PROFILES[defn.campaign.llm.profile]
        if defn.template.get("configuration_authority") == "campaign_yaml_v1":
            from .execution.acceptance_scope import VERSION
            tc["acceptance_scope_version"] = VERSION
            tc["campaign"]["llm_profile_sha256"] = llm_profile.as_record()["profile_sha256"]
        if _reusable_target_input(defn):
            from .execution.acceptance_scope import TARGET_INPUT_POLICY
            tc["qualification_target_policy"] = TARGET_INPUT_POLICY
        acceptance, blockers = (check_provider_and_acceptance(
            defn, registry, config=tc, source_root=source_root) if certified else ({}, []))
        if tc["campaign"]["provider_limits"]["max_output_tokens_per_call"] < llm_profile.max_tokens:
            raise PrepareError("provider max_output_tokens_per_call is below the LLM profile max_tokens")
        from .execution.tranche_controller import _config_options, context_budget_kb
        _config_options(tc)
        # The static target plus the dynamic context target must fit the model's window.
        from .llm.context_blocks import preflight as context_preflight
        context_check = context_preflight(
            requested_model=llm_profile.requested_model, max_output_tokens=llm_profile.max_tokens,
            window_tokens=(defn.campaign.llm.server or {}).get("max_model_len"), total_kb=context_budget_kb(tc))
        if not context_check["core_fits"]:
            raise PrepareError(f"LLM context preflight: {context_check['core_tokens']} estimated input tokens exceed "
                               f"{context_check['limit_tokens']} (0.9 x ({context_check['window_tokens']}-token window "
                               f"- {llm_profile.max_tokens} output)); raise llm.server.max_model_len or lower "
                               "the tranche_controller option context_budget_kb")
        enabled = sorted(set(tc["campaign"]["capabilities"]) | {defn.template["evaluator"]["family"]})
        activation = {"schema": "trex.production-activation.v1", "status": "draft",
                      "config_sha256": digest(tc), "runtime_source_profile": RUNTIME_SOURCE_PROFILE,
                      "source_files": closure,
                      "launch": {"worker_gpus": list(launch.worker_gpus), "max_wall_h": launch.max_wall_h,
                                 "llm_model": llm_profile.requested_model, "enabled_families": enabled},
                      "acceptance": acceptance, "context_preflight": context_check,
                      **({"provider_preflight": registry["llm_provider"]} if "llm_provider" in registry else {}),
                      "prepared_by": "trex prepare",
                      "review": {"status": "not_reviewed", "required": "trex approve --reviewer <id>"}}
        if not certified:
            activation.update(status="prepared_unverified", review={"status": "not_requested"})
        atomic_json(run / FILES["activation_draft"], activation)
        draft = {**tc, "production_activation": _ref(run / FILES["activation_draft"])}
        atomic_json(run / FILES["controller_config_draft"], draft)
        if not certified:
            atomic_json(run / FILES["activation"], activation)
            atomic_json(run / FILES["controller_config"],
                        {**tc, "production_activation": _ref(run / FILES["activation"])})
        atomic_json(run / FILES["observation_protocols"], {"configured": observations, "status": observation_status})
        atomic_json(run / FILES["proton_config"], {"status": "configured" if proton else "unavailable",
                                                   "reason": proton_reason, "proton": proton})
        atomic_json(run / FILES["operational_values"], operational_values(defn, launch, tc, L_cap))
        executable_paths = bind_runtime_executables(defn, run, installation_env)
        claude_binary = executable_paths.get('claude_binary', installation_env.get(
            'TREX_CLAUDE_BINARY', defn.campaign.llm.binary))
        write_run_campaign(defn, run, source_root=source_root, launch=launch, families=enabled,
                           claude_binary=claude_binary, executable_paths=executable_paths)
        write_launch_scripts(run, launch, python=args.python, foldseek=executable_paths.get(
                             'foldseek_binary', installation_env.get("TREX_FOLDSEEK_BIN")),
                             dry_run=args.dry_run, target_neutral="resolved_parts" in defn.template,
                             allocation_cutoff=True, af2_compilation_cache=True,
                             claude_proxy=defn.campaign.llm.model.startswith("claude-cli/"),
                             owned_local_server=bool(defn.campaign.llm.server))
        hints = installation_hints(selected, installation_env)
        if defn.campaign.llm.model.startswith("claude-cli/") and "TREX_CLAUDE_PROXY_MODULE" not in installation_env:
            # The launch loads no proxy module unless the installation profile names one.
            hints = sorted(hints + ["claude cli: installation profile does not set TREX_CLAUDE_PROXY_MODULE; "
                                    "launch.sbatch loads no proxy module (set it where compute nodes reach "
                                    "api.anthropic.com only through one)"])
        status = "draft_blocked" if blockers else "prepared"
        manifest = {"schema": MANIFEST_SCHEMA, "run_id": run.name, "run": str(run), "status": status,
                    "dry_run": bool(args.dry_run), "created_at": started, "host": socket.gethostname(),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "user": os.environ.get("USER"),
                    "python": args.python, "git_head": source_manifest["git_head"],
                    "git_dirty": bool(source_manifest["git_status_porcelain"].strip()),
                    "inputs": {"campaign_config": {"path": str(defn.yaml_path), "sha256": defn.yaml_sha256},
                               "template": {"path": str(defn.template_path), "sha256": defn.template_sha256},
                               "target_constraint": _ref(defn.constraint_path),
                               "receipt_registry": {"path": registry["path"], "sha256": registry["sha256"],
                                   **({"qualification_input_binding": registry["qualification_input_binding"]}
                                      if "qualification_input_binding" in registry else {})},
                               "installation_profile": _ref(installation), "target": target},
                    "launch": launch.as_dict(), "llm": llm_profile.as_record(),
                    "configuration_resolution": {"authority": defn.template.get("configuration_authority", "legacy"),
                        "launch_sources": launch_origins, "resolved_template_sha256": digest(defn.template),
                        "charged_worker_gpus": {"value": len(launch.worker_gpus),
                            "origin": "derived: launch.worker_gpus; separate serving GPU excluded"}},
                    "selection": {"methods": rows, "observations": observation_status,
                                  "proton": {"status": "configured" if proton else "unavailable",
                                             "reason": proton_reason}},
                    "evaluator": {"report": evaluator["report"], "profile": evaluator["profile"],
                                  "evaluator_profile_sha256": digest(evaluator["profile"]),
                                  "target_profile_sha256": digest(target_profile),
                                  "target_constraint_sha256": digest(constraint)},
                    "approval_blockers": blockers, "installation_hints": hints,
                    "files": {**{key: _ref(run / name) for key, name in FILES.items()
                              if (run / name).is_file() and key not in {"manifest", "report", "resolved_methods"}},
                              **native_config_files},
                    "location_rule": (f"production runs live under the campaign run.archive_root "
                                      f"({defn.campaign.run.archive_root})/<run-id>"),
                    "next": (f"trex approve --run {run} --reviewer <id>" if status == "prepared"
                             else "resolve the approval_blockers listed in this manifest, "
                                  "then prepare a new run")}
        from .context_profiles import preset_record
        manifest["configuration_resolution"]["context"] = {
            **preset_record(defn.campaign.execution),
            "llm_profile_sha256": llm_profile.as_record()["profile_sha256"],
            "qualification": "see acceptance receipts; preset name alone grants no authority"}
        if not certified:
            manifest["certification"] = "not_requested"
            manifest["next"] = f"sbatch {run / 'launch.sbatch'}"
        atomic_json(run / FILES["manifest"], manifest)
        verification = run_verification(run, stage="draft", python=args.python)
        if verification.get("status") != "passed":
            raise PrepareError(["frozen-source draft verification failed: "
                                + json.dumps(verification.get("errors"))[:2000]])
        report.update(status=status, blockers=blockers, selection=manifest["selection"],
                      verification=verification.get("summary"))
        atomic_json(run / FILES["report"], report)
        print(json.dumps({"status": status, "run": str(run), "selected": selected,
                          "unavailable": {f: r["reason"] for f, r in rows.items() if r["status"] != "selected"},
                          "observations": observation_status, "approval_blockers": blockers}, indent=2,
                         sort_keys=True))
        return 0 if status == "prepared" else 3
    except PrepareError as exc:
        report.update(status="failed", fatal=exc.reasons)
        _fail_run(run, report)
        raise
    except BaseException as exc:
        report.update(status="failed", fatal=[f"{type(exc).__name__}: {exc}"])
        _fail_run(run, report)
        raise


def _fail_run(run: Path, report: dict) -> None:
    """A failed preparation keeps only its report; nothing launchable remains."""
    for name in (FILES["launch"], FILES["post_drain"], FILES["activation_draft"],
                 FILES["controller_config_draft"], FILES["controller_config"], FILES["activation"], FILES["campaign"]):
        if (run / name).exists():
            (run / name).rename(run / (name + ".failed"))
    atomic_json(run / FILES["report"], report)
    manifest = run / FILES["manifest"]
    if manifest.is_file():
        value = _json(manifest)
        value.update(status="failed", fatal=report.get("fatal"))
        atomic_json(manifest, value)


def _stage_b_basis(entry) -> str:
    if entry is None:
        return "Independent preparation permits single and mixed centers without a prior-stage prerequisite"
    return entry.get("basis", "template value") if isinstance(entry, dict) else "template value"


def operational_values(defn: Definition, launch: Launch, tc: dict, L_cap: float) -> dict:
    """Operational choices and the template decisions they implement, with formulas (overridable)."""
    if "resolved_parts" in defn.template:
        return {"schema": "trex.operational-values.v1",
                "values": {"canonical_evaluation_attempt_cap_s": L_cap,
                           "evaluator_outage_consecutive_failures": tc["evaluator_outage_consecutive_failures"],
                           "provider_limits": tc["campaign"]["provider_limits"],
                           "evaluation_tranche_size": tc["evaluation_tranche_size"],
                           "optional_proton": tc.get("proton")},
                "resolved_parts_sha256": defn.template["resolved_parts_sha256"],
                "meaning": "Resolved configuration, not scientific qualification"}
    decisions = defn.template["decisions"]
    proton = tc.get("proton") or {}
    return {"schema": "trex.operational-values.v1",
            "values": {
                "evaluator_outage_consecutive_failures": {"value": tc["evaluator_outage_consecutive_failures"],
                                                          "decision": "evaluator_outage_policy", **decisions["evaluator_outage_policy"]},
                "proton.release_on_lane_unavailable_after_s": {"value": proton.get("release_on_lane_unavailable_after_s"),
                                                               "decision": "proton_unavailable_release", **decisions["proton_unavailable_release"]},
                "proton.release_unused_if_no_eligible_parent_after_gpu_h": {
                    "value": proton.get("release_unused_if_no_eligible_parent_after_gpu_h"),
                    "formula": decisions["proton_unused_release"]["values"]["formula"], "total_gpu_h": launch.worker_budget_gpu_h,
                    "decision": "proton_unused_release"},
                "proton.limits": {"value": proton.get("limits"),
                    **({"basis": "Shared campaign budget",
                        "formula": "whole campaign worker GPU-h and CPU-h; per-execution reservation"}
                       # The goals variant's shared-budget decision `proton_budget_scope` has no per-lane formula, also when
                       # the pH lane itself was not resolved (proton is then empty).
                       if ((proton.get("limits") or {}).get("scope") == "campaign"
                           or decisions["proton_budget_scope"]["values"].get("scope") == "campaign") else
                       {"decision": "proton_budget_scope", "formula": decisions["proton_budget_scope"]["values"]["gpu_h_formula"]})},
                "proton.auto_prepare_stage_a": {"value": proton.get("auto_prepare_stage_a"), "decision": "proton_auto_prepare_stage_a"},
                "proton.stage_b_preparation": {
                    "value": (proton.get("stage_b_preparation", "independent") if proton else None),
                    "basis": _stage_b_basis(defn.template.get("proton", {}).get("stage_b_preparation"))},
                "canonical_evaluation_attempt_cap_s": {"value": L_cap, "basis": defn.template["tranche_controller"]["canonical_evaluation_attempt_cap_s"]},
                "provider_limits": {"value": tc["campaign"]["provider_limits"],
                                    "basis": defn.template["tranche_controller"]["provider_limits"]["basis"]},
                "length_policy": ({"decision": "binder_length_policy_revision", **decisions["binder_length_policy_revision"]["values"]} if "binder_length_policy_revision" in decisions
                                  else {"decision": "binder_length_policy", **decisions["binder_length_policy"]["values"]}),
                "complexa_mcts_initial_default": ({"decision": "complexa_mcts_initial_default", **decisions["complexa_mcts_initial_default"]["values"]}
                                                  if "complexa_mcts_initial_default" in decisions else None),
                "export_count_guidance": {"decision": "export_count_guidance", **decisions["export_count_guidance"]["values"]}},
            "proton_lane": ("configured" if proton else
                            "disabled (runtime_lane)" if "runtime_lane" in defn.template.get("proton", {}) else "unavailable"),
            "meaning": "operational values are explicit configuration, not scientific qualification"}


def installation_hints(selected: list, env: dict) -> list:
    families = set(selected) | {"structure_refilter"}
    hints = []
    for family in sorted(families):
        group = "complexa" if family.startswith("complexa_") else family
        for key in INSTALLATION_HINTS.get(group, ()):
            if key not in env and key not in os.environ:
                hints.append(f"{family}: installation profile does not set {key} (checked at launch preflight)")
    return sorted(set(hints))


# ---------------------------------------------------------------------------
# Verification inside the frozen snapshot environment
# ---------------------------------------------------------------------------

def run_verification(run: Path, *, stage: str, python: str) -> dict:
    """Execute ``verify-run`` with the snapshot code and the run profile (like the launch)."""
    env = {k: v for k, v in os.environ.items()
           if (not k.startswith("TREX_") or k in INHERITED_AUTH_ENV) and k != "PYTHONPATH"}
    command = ["bash", "-c", 'set -a; source "$1"; set +a; shift; exec "$@"', "trex-run-profile",
               str(run / FILES["runtime_profile"]), python, "-m", "trex.cli", "verify-run",
               "--run", str(run), "--stage", stage]
    result = subprocess.run(command, cwd=run / "source", env=env, capture_output=True, text=True)
    path = run / f"verification_{stage}.json"
    if path.is_file():
        value = _json(path)
    elif stage not in {"draft", "approved"} and result.returncode == 0:
        value = {"status": "passed", "errors": []}  # launch/drain/export write no file
    else:
        value = {"status": "failed", "errors": [result.stderr[-4000:] or result.stdout[-4000:]]}
    value["returncode"] = result.returncode
    if result.returncode != 0 and value.get("status") == "passed":
        value["status"] = "failed"
    return value


def _manifest_files_unchanged(run: Path, manifest: dict, keys=None) -> list:
    problems = []
    for key, ref in manifest["files"].items():
        if keys is not None and key not in keys:
            continue
        path = Path(ref["path"])
        if not path.is_file() or file_sha256(path) != ref["sha256"]:
            problems.append(f"run file changed: {path}")
    return problems


def verify_run(args) -> int:
    """Internal stage check inside the frozen snapshot (draft | approved | launch | drain | export).

    ``drain`` (POST) is the launch check without the Claude CLI binary: the POST drain
    makes no LLM call, so a pruned or changed pinned Claude version must not block it."""
    run = Path(args.run).resolve()
    out = run / f"verification_{args.stage}.json"
    result = {"schema": VERIFICATION_SCHEMA, "stage": args.stage, "run": str(run), "status": "failed",
              "errors": [], "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "executed_source": str(REPO_ROOT)}
    try:
        manifest = _json(run / FILES["manifest"])
        if Path(REPO_ROOT) != (run / "source").resolve():
            raise ValueError(f"verify-run must execute the run's frozen source, not {REPO_ROOT}")
        problems = _manifest_files_unchanged(run, manifest)
        from .execution.production import source_files
        if source_files(REPO_ROOT) != _json(run / FILES["runtime_closure"])["files"]:
            problems.append("frozen source runtime closure changed")
        if problems:
            raise ValueError(problems)
        if args.stage in {"launch", "drain", "export"}:
            result["summary"] = _check_approval(run, manifest)
            if args.stage in {"launch", "drain"}:
                result["summary"]["configuration"] = _verify_configuration(run, manifest, stage=args.stage)
            elif 'executables' in manifest.get('files', {}):
                check_runtime_executables(run, required=True, names={'foldseek_binary', 'mmseqs_binary'})
        else:
            result["summary"] = _verify_configuration(run, manifest, stage=args.stage)
        result["status"] = "passed"
    except BaseException as exc:  # noqa: BLE001 - recorded, then non-zero exit
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    if args.stage in {"draft", "approved"}:
        atomic_json(out, result)
    print(json.dumps({"stage": args.stage, "status": result["status"], "errors": result["errors"]}, indent=2))
    return 0 if result["status"] == "passed" else 2


def _campaign_env(run: Path):
    from .campaign.config import load_campaign
    campaign = load_campaign(run / FILES["campaign"])
    return campaign, campaign.environment()


def _require_prepared_complexa_target(preflight, families) -> None:
    """A selected generator's CPU-readable target binding is not a CUDA warning."""
    if not any(family.startswith("complexa_") for family in families):
        return
    checks = [check for check in preflight.checks if check.name == "Complexa native target"]
    if len(checks) != 1 or checks[0].status != "ok":
        detail = "; ".join(check.detail for check in checks) or "native target check missing"
        raise ValueError(
            "Prepared Complexa generation target is not verified: " + detail
            + ". Check the effective TREX_COMPLEXA_REPO; registering only in "
              "TREX_LEGACY_COMPLEXA_REPO does not configure generation. Prepare a new run."
        )


def _verify_configuration(run: Path, manifest: dict, *, stage: str) -> dict:
    """Every production gate on the frozen config, in the campaign's exact environment."""
    from .campaign.environment import applied_environment
    from .campaign.preflight import preflight_campaign
    from .execution import production
    from .methods.registry import MethodRegistry
    from .methods.resolve import CampaignMethods, ReceiptVerifier, resolve
    from .execution.acceptance_scope import reuses_target_qualification
    campaign, env = _campaign_env(run)
    if 'executables' in manifest.get('files', {}):
        bound = set(_json(run / FILES['executables'])['executables'])
        check_runtime_executables(run, required=stage != 'draft',
                                  names=bound - {'claude_binary'} if stage == 'drain' else None)
    config_name = FILES["controller_config_draft"] if stage == "draft" else FILES["controller_config"]
    config = _json(run / config_name)
    with applied_environment(env):
        report = production.activation_report(config, source_root=REPO_ROOT,
                                              stage="draft" if stage == "draft" else "reviewed")
        activation = report["activation"]
        campaign_methods = CampaignMethods.from_tranche_config(config, activation=activation)
        verifier = ReceiptVerifier(target_profile_sha256=digest(config["target_profile"]),
                                   evaluator_profile_sha256=digest(config["evaluator_profile"]),
                                   mode=config["mode"], repo_root=REPO_ROOT,
                                   reuse_target_qualification=reuses_target_qualification(config))
        resolved = resolve(MethodRegistry.discover(), campaign_methods, verifier=verifier)
        not_executable = [f for f, m in resolved.core_methods() if not m.executable]
        if not_executable:
            raise ValueError(f"core methods resolved non-executable in the run environment: {not_executable}")
        if sorted(campaign.effective_families) != activation["launch"]["enabled_families"]:
            raise ValueError("campaign enabled families differ from the activation launch")
        from dataclasses import replace
        checked_campaign = replace(campaign, config=replace(campaign.config, execution=replace(
            campaign.config.execution, tranche_config_path=str(run / config_name))))
        preflight = preflight_campaign(checked_campaign, require_backends=False, require_model=False,
                                       allow_draft_activation=stage == "draft")
        _require_prepared_complexa_target(preflight, campaign.effective_families)
        if preflight.failures:
            raise ValueError("Required campaign preflight failed: " + "; ".join(
                f"{check.name}: {check.detail}" for check in preflight.failures))
        document = resolved.document()
        target = run / FILES["resolved_methods"]
        if stage == "draft":
            atomic_json(target, document)
        elif json.loads(json.dumps(document)) != _json(target):
            raise ValueError("resolved methods differ from the prepared resolution (environment or source drift)")
        probe = None
        if stage == "approved":
            probe = _controller_probe(run, campaign, config, document)
    failing = [{"name": c.name, "detail": c.detail} for c in preflight.checks if c.status == "fail"]
    warnings = [{"name": c.name, "detail": c.detail} for c in preflight.checks if c.status == "warn"]
    return {"core_methods": report["core_methods"], "optional_lanes": report["optional_lanes"],
            "observation_protocols": report["observation_protocols"],
            "resolved_methods_sha256": file_sha256(run / FILES["resolved_methods"]),
            "enabled_families": activation["launch"]["enabled_families"],
            "preflight_failures_without_backend_requirement": failing, "preflight_warnings": warnings,
            "controller_probe": probe,
            "note": ("backend/model availability is enforced by `trex design` preflight on the GPU launch node "
                     "(require_backends/require_model); node-local CUDA checks cannot be run on a CPU node")}


def _controller_probe(run: Path, campaign, config: dict, document: dict) -> dict:
    """Start the real production TrancheController on a throwaway archive (approval only)."""
    from .archive import Archive
    from .execution import campaign_runtime
    from .execution.tranche_controller import TrancheController
    from .schemas import TargetConstraint
    probe_root = run / "approval" / f"controller_probe_{int(time.time())}"
    constraint = TargetConstraint(**_json(run / FILES["target_constraint"]))
    adapter = TrancheController(Archive(probe_root / "archive"), target=constraint,
                                target_pdb=campaign.target.pdb_path, config=config)
    adapter.qualify_evaluator(Path(config["evaluator_qualification_report"]) if config.get("evaluator_qualification_report") else None)
    caps = campaign_runtime.capabilities(adapter)
    frozen = _json(probe_root / "archive" / "resolved_methods.json")
    if frozen != document:
        raise ValueError("controller-frozen resolved methods differ from the verified resolution")
    return {"archive": str(probe_root / "archive"), "core_executable": sorted(
                f for f, c in caps.items() if c.get("executable")),
            "optional_lanes": adapter.optional_lanes}


def _check_approval(run: Path, manifest: dict) -> dict:
    from .execution.production import REVIEWED_STATUS
    from .qualification.policy import required
    if manifest.get("certification") == "not_requested" and not required(_json(run / FILES["controller_config"])):
        return {"certification": "not_requested", "approved_by": None}
    approval_path = run / FILES["approval"]
    if not approval_path.is_file():
        raise ValueError("run is not approved: `trex approve --run <run> --reviewer <id>`")
    approval = _json(approval_path)
    if approval.get("schema") != APPROVAL_SCHEMA or approval.get("status") != "approved":
        raise ValueError("invalid approval record")
    for key in ("activation", "controller_config", "campaign", "runtime_profile"):
        ref = approval["files"][key]
        if file_sha256(Path(ref["path"])) != ref["sha256"]:
            raise ValueError(f"approved file changed after approval: {ref['path']}")
    if "resolved_methods" in approval["files"]:
        ref = approval["files"]["resolved_methods"]
        if file_sha256(Path(ref["path"])) != ref["sha256"]:
            raise ValueError("approved method resolution changed after approval")
    if approval["run_manifest_sha256"] != file_sha256(run / FILES["manifest"]):
        raise ValueError("run manifest changed after approval")
    if _json(run / FILES["activation"]).get("status") != REVIEWED_STATUS:
        raise ValueError("activation is not reviewed")
    return {"approved_by": approval["reviewer"], "approved_at": approval["approved_at"]}


# ---------------------------------------------------------------------------
# approve
# ---------------------------------------------------------------------------

def approve(args) -> int:
    from .execution.production import REVIEWED_STATUS
    run = Path(args.run).expanduser().resolve()
    reviewer = (args.reviewer or "").strip()
    if not REVIEWER_ID.fullmatch(reviewer) or reviewer.lower() in {"auto", "automatic", "trex", "none", "draft"}:
        raise PrepareError("approve requires an explicit human reviewer ID")
    manifest = _json(run / FILES["manifest"])
    if manifest.get("status") != "prepared":
        raise PrepareError(f"run status is {manifest.get('status')!r}; only a prepared run without approval "
                           f"blockers can be approved ({manifest.get('approval_blockers') or manifest.get('fatal')})")
    if (run / FILES["approval"]).exists() or (run / FILES["activation"]).exists():
        raise PrepareError("run already approved (or a previous approval is in place)")
    problems = _manifest_files_unchanged(run, manifest)
    if problems:
        raise PrepareError(problems)
    draft = _json(run / FILES["activation_draft"])
    config_draft = _json(run / FILES["controller_config_draft"])
    body = {k: v for k, v in config_draft.items() if k != "production_activation"}
    if draft.get("status") != "draft" or draft.get("config_sha256") != digest(body):
        raise PrepareError("draft activation does not match the draft controller config")
    now = time.time()
    activation = {**draft, "status": REVIEWED_STATUS,
                  "review": {"status": "reviewed", "reviewer": reviewer, "approved_at": now,
                             "note": args.note or "", "draft_sha256": file_sha256(run / FILES["activation_draft"]),
                             "scope": "bounded production of this run directory only; not scientific "
                                      "or experimental validation"}}
    atomic_json(run / FILES["activation"], activation)
    atomic_json(run / FILES["controller_config"], {**body, "production_activation": _ref(run / FILES["activation"])})
    verification = run_verification(run, stage="approved", python=manifest["python"])
    if verification.get("status") != "passed":
        rejected = run / "approval" / f"rejected_{int(now)}"
        rejected.mkdir(parents=True, exist_ok=True)
        for name in (FILES["activation"], FILES["controller_config"], "verification_approved.json"):
            if (run / name).exists():
                (run / name).rename(rejected / name)
        atomic_json(rejected / "verification.json", verification)
        raise PrepareError(["approval verification failed; nothing approved: "
                            + json.dumps(verification.get("errors"))[:2000]])
    verification_path = run / "verification_approved.json"
    if not verification_path.is_file():
        atomic_json(verification_path, verification)
    approval = {"schema": APPROVAL_SCHEMA, "status": "approved", "reviewer": reviewer, "approved_at": now,
                "note": args.note or "", "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "run_manifest_sha256": file_sha256(run / FILES["manifest"]),
                "files": {key: _ref(run / FILES[key]) for key in ("activation", "controller_config", "campaign",
                                                                  "runtime_profile", "launch", "post_drain",
                                                                  "resolved_methods")},
                "verification": _ref(verification_path),
                "submit": f"sbatch {run / FILES['launch']}",
                "meaning": "reviewed bounded production entry; experimental endpoints stay unmeasured"}
    atomic_json(run / FILES["approval"], approval)
    # Dry-run the exact launch-stage check of launch.sbatch once here, on CPU, before the
    # job is submitted (it otherwise first runs inside the GPU allocation).
    launch_check = run_verification(run, stage="launch", python=manifest["python"])
    if launch_check.get("status") != "passed":
        rejected = run / "approval" / f"rejected_{int(now)}"
        rejected.mkdir(parents=True, exist_ok=True)
        for name in (FILES["approval"], FILES["activation"], FILES["controller_config"], "verification_approved.json"):
            if (run / name).exists():
                (run / name).rename(rejected / name)
        atomic_json(rejected / "verification_launch.json", launch_check)
        raise PrepareError(["launch verification dry-run failed; nothing approved: "
                            + json.dumps(launch_check.get("errors"))[:2000]])
    print(json.dumps({"status": "approved", "run": str(run), "reviewer": reviewer,
                      "submit": approval["submit"], "launch_verification": "passed (CPU dry-run)"}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# POST: drain admitted canonical L before export
# ---------------------------------------------------------------------------

class _DrainInterrupted(BaseException):
    """A stop signal ends the POST drain through its cleanup, never mid-file."""


def drain(args) -> int:
    """Dispatch only committed work of a stopped campaign until it is drained.

    Committed work = admitted canonical L, admitted advisory observations and the
    tau-calibration repeats committed with already reserved Stage A blocks
    (the controller admits them once each member's canonical L is complete and
    writes the calibration receipt; they drain like L). No planning or generation.

    The drain holds the archive's controller lock, stops at the allocation end
    (SLURM_JOB_END_TIME / TREX_ALLOCATION_DEADLINE_EPOCH), and a stop signal, the
    deadline or an error ends running work through the controller's worker drain
    (stopped, parsed and settled as an administrative interrupt) before the receipt
    is finalized; nothing is left ``running``.

    Once the receipt says drained, ``final_su.json`` (``trex.final_su.compute``) is written
    in the run directory with the Foldseek binary pinned at prepare (``status: unknown`` with the
    reason when it cannot be computed, e.g. a malformed acknowledgement file; the exit code is the
    drain's)."""
    import signal
    import threading
    from functools import partial
    from .archive import Archive
    from .campaign.environment import applied_environment
    from .campaign.runtime import RuntimePaths, WorkerSlot
    from .execution.deadline import allocation_deadline
    from .execution.tranche_controller import TrancheController
    from .schemas import ActionCandidate, TargetConstraint
    run = Path(args.run).resolve()
    manifest = _json(run / FILES["manifest"])
    _check_approval(run, manifest)
    from .execution import cutoff
    if cutoff.enabled(_json(run / FILES["controller_config"])):
        raise PrepareError("This campaign uses its original allocation only; run CPU readout, not POST GPU drain")
    campaign, env = _campaign_env(run)
    workers = [g.strip() for g in args.worker_gpus.split(",") if g.strip()]
    wall = _number(args.max_wall_h, "--max-wall-h")
    if not workers or len(set(workers)) != len(workers):
        raise PrepareError("--worker-gpus must list unique GPU indices")
    post = run / "post"
    post.mkdir(exist_ok=True)
    receipt = {"schema": DRAIN_SCHEMA, "run": str(run), "status": "running", "started_at": time.time(),
               "job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(), "worker_gpus": workers,
               "scope": ("admitted canonical L, admitted advisory observations and committed tau-calibration "
                         "repeats; no planning or generation")}
    path = post / f"drain_{os.environ.get('SLURM_JOB_ID', int(time.time()))}.json"
    atomic_json(path, receipt)
    config = _json(run / FILES["controller_config"])
    constraint = TargetConstraint(**_json(run / FILES["target_constraint"]))
    pool, stop_reason, handlers, lock_fd = [], [], {}, None
    allocation_before = os.environ.get("TREX_ALLOCATION_DEADLINE_EPOCH")

    def request_stop(signum, frame):
        stop_reason.append(f"POST drain received signal {signum}")
        # As in the controller's handler: lease watchers and worker termination then end
        # within ~30 s, inside the scheduler's kill wait, so the cleanup below completes.
        os.environ["TREX_ALLOCATION_DEADLINE_EPOCH"] = str(time.time() + 30)
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)  # a second signal never interrupts the cleanup
        raise _DrainInterrupted(stop_reason[0])
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            handlers[sig] = signal.signal(sig, request_stop)
    from . import controller
    try:
        with applied_environment({**env, "TREX_LLM_AUDIT_DIR": str(run / "archive" / "llm_inputs")}):
            archive = Archive(run / "archive")
            lock_fd = controller._acquire_controller_lock(archive.root)  # never beside a live controller
            chain_seq = [0]
            try:
                adapter = TrancheController(archive, target=constraint, target_pdb=campaign.target.pdb_path,
                                            config=config)
                state = adapter.ledger.read()
                if not state.get("scientific_stop_requested"):
                    raise PrepareError("POST drain requires a recorded generation stop: "
                                       "scripts/tranche_operator.py --archive-root <run>/archive stop-generation --note ...")
                controller.TARGET_PDB_PATH = Path(campaign.target.pdb_path)
                controller.TARGET_CHAIN_IDS = tuple(constraint.chain_ids)
                controller.TARGET_RES_COUNT = len(config["target_profile"]["residue_mapping"])
                controller.RUN_SEED = campaign.config.run.seed
                frozen_seed = getattr(adapter, "campaign_seed", None)
                if frozen_seed is not None and frozen_seed != controller.RUN_SEED:
                    raise PrepareError("run.seed differs from the frozen canonical evaluation seed of this campaign")
                pending, retries, deferred = [], {}, set()
                # Same order as the controller resume: salvage finished worker receipts, then
                # refuse unresolved claims (operator: tranche_operator.py resolve-held / release-claimed).
                controller._recover_worker_outputs(archive, constraint, chain_seq)
                adapter.assert_recovery_settled()
                adapter.recover_auxiliary_attempts()  # as the resume: observations held, canaries closed
                adapter.qualify_evaluator(Path(config["evaluator_qualification_report"]) if config.get("evaluator_qualification_report") else None)
                receipt["before"] = adapter.ledger.summary()
                paths = RuntimePaths.from_environment()
                pool = [WorkerSlot(i, gpu) for i, gpu in enumerate(workers)]
                dispatch = partial(controller._dispatch_candidate_to_gpu, runtime_paths=paths)
                deadline = allocation_deadline(wall) - 300
                receipt["deadline"] = deadline
                round_id = 0
                while True:
                    controller.supervise_worker_slots(pool, archive=archive, target=constraint,
                                                      auto_chain_sequence=chain_seq,
                                                      dependencies=controller._worker_supervision_dependencies(),
                                                      campaign_deadline=deadline)
                    held = [slot for slot in pool if slot.busy and getattr(slot, "settlement_error", "")]
                    if held:
                        # As in the controller loop: a worker the ledger refused to settle
                        # stops the drain at once instead of holding it to the allocation deadline.
                        from .execution.worker_accounting import SettlementIntegrityError
                        errors = "; ".join(f"{slot.cand.candidate_id}: {slot.settlement_error}" for slot in held)
                        for slot in held:
                            slot.free()
                        raise SettlementIntegrityError("Finished worker(s) not settled in the tranche ledger: " + errors)
                    # Blinded completions, committed calibration repeats and the receipt (drain like L).
                    adapter.service_ph_tau()
                    adapter.queue_evaluations(pending)
                    by_id = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
                    round_id += 1
                    started = controller._dispatch_pending_to_free_slots(
                        pool, pending, by_id, archive=archive, target=constraint,
                        target_pdb=str(campaign.target.pdb_path), archive_root=archive.root, round_id=round_id,
                        dispatch_fn=dispatch, dispatch_retries=retries, dispatch_defer_seen=deferred)
                    if not pending and not any(slot.busy for slot in pool):
                        break
                    if time.time() >= deadline:
                        raise TimeoutError("POST drain allocation deadline reached with admitted L outstanding")
                    if pending and not started and not any(slot.busy for slot in pool):
                        raise RuntimeError("admitted L cannot be dispatched (inspect tranche_operator.py status)")
                    time.sleep(5)
                # This receipt answers "did the admitted L drain?", not "may
                # planning run?", so it reads outstanding L together with the safety terms.
                from .execution.tranches import drain_complete
                adapter.quarantine_settled_incompletes()  # settled closures do not hold the drain
                barrier = adapter.ledger.barrier()
                receipt.update(after=adapter.ledger.summary(), barrier=barrier,
                               status="drained" if drain_complete(barrier) else "incomplete")
            finally:
                busy = [slot.gpu_id for slot in pool if slot.busy]
                if busy:
                    # Stop, parse and settle (administrative interrupt: no canonical attempt is used).
                    controller.drain_worker_slots(
                        pool, grace_seconds_per_slot=0.0, archive=archive, target=constraint,
                        auto_chain_sequence=chain_seq, dependencies=controller._worker_supervision_dependencies(),
                        campaign_deadline=time.time(), operator_shutdown_reason=stop_reason[0] if stop_reason else "")
                    receipt["terminated_at_exit"] = busy
    except _DrainInterrupted as exc:
        receipt.update(status="failed", error=f"interrupted: {exc}")  # not drained; the next drain resumes
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if stop_reason:  # the handler shortened it for the cleanup only
            if allocation_before is None:
                os.environ.pop("TREX_ALLOCATION_DEADLINE_EPOCH", None)
            else:
                os.environ["TREX_ALLOCATION_DEADLINE_EPOCH"] = allocation_before
        if lock_fd is not None:
            os.close(lock_fd)
        receipt["finished_at"] = time.time()
        atomic_json(path, receipt)
    summary = {"status": receipt["status"], "receipt": str(path)}
    if receipt["status"] == "drained":
        # The reported final SU, from the drained archive, with the prepare-pinned Foldseek.
        from . import final_su
        check_runtime_executables(run, required=True, names={"foldseek_binary"})
        foldseek = _json(run / FILES["executables"])["executables"]["foldseek_binary"]["path"]
        with applied_environment(env):
            try:
                result = final_su.compute(run, foldseek_binary=foldseek)
            except (ValueError, TypeError) as exc:
                # The receipt is already drained; an unknown result replaces an
                # earlier final_su.json instead of leaving it stale (e.g. a malformed acknowledgement).
                result = final_su.not_computed(exc)
        atomic_json(run / FILES["final_su"], result)
        summary.update(final_su=str(run / FILES["final_su"]), final_su_status=result["status"])
        if result["status"] != "final":  # The command's own reason for this status
            print(f"WARNING: final_su.json status is {result['status']}: {final_su.status_warning(result)}",
                  file=sys.stderr)
    print(json.dumps(summary, indent=2))
    return 0 if receipt["status"] == "drained" else 3


def latest_drain_receipt(run: Path) -> tuple[Path | None, dict]:
    """The newest POST drain receipt of a run (``post/drain_*.json`` by ``started_at``)."""
    newest = None
    for path in (Path(run) / "post").glob("drain_*.json"):
        try:
            value = _json(path)
        except (OSError, ValueError):
            value = None
        value = value if isinstance(value, dict) else {"status": "unreadable"}
        started = value.get("started_at")
        when = started if type(started) in (int, float) else path.stat().st_mtime
        if newest is None or (when, path.name) > newest[0]:
            newest = ((when, path.name), path, value)
    return (None, {}) if newest is None else newest[1:]


def drain_status(args) -> int:
    """``trex drain-status``: exit 0 only if the latest POST drain receipt is ``drained``."""
    run = Path(args.run).resolve()
    from .execution import cutoff
    config = _json(run / FILES["controller_config"]) if (run / FILES["controller_config"]).is_file() else {}
    if cutoff.enabled(config):
        receipt = cutoff.read(run / "archive")
        print(json.dumps({"run": str(run), "completion_policy": cutoff.POLICY, **receipt}, indent=2))
        return 0 if receipt["status"] == "closed" else 3
    path, receipt = latest_drain_receipt(run)
    status = ("no_drain_receipt" if path is None else
              "invalid_receipt" if receipt.get("schema") != DRAIN_SCHEMA else receipt.get("status"))
    print(json.dumps({"run": str(run), "receipt": None if path is None else str(path), "status": status,
                      "started_at": receipt.get("started_at"), "finished_at": receipt.get("finished_at"),
                      "barrier": receipt.get("barrier")}, indent=2, sort_keys=True))
    if status != "drained":
        print(f"REFUSED: export requires the latest POST drain receipt to be drained (latest: {status}); run "
              "post_drain.sbatch (trex drain) until it reports drained", file=sys.stderr)
        return 3
    return 0


def readout(args) -> int:
    """CPU-only final accounting over a verified, fixed allocation cutoff."""
    from . import controller, final_su
    from .execution import cutoff
    run = Path(args.run).resolve()
    if not (run / FILES["controller_config"]).is_file():
        raise PrepareError(f"{run} is not a prepared run directory (no {FILES['controller_config']})")
    if not (run / "archive").is_dir():
        raise PrepareError(f"{run} has no archive: the run has not been launched")
    if not cutoff.enabled(_json(run / FILES["controller_config"])):
        raise PrepareError("Historical campaign: use its recorded POST drain/readout procedure")
    lock = controller._acquire_controller_lock(run / "archive")
    started, cpu_started = time.time(), time.process_time()
    try:
        before = cutoff.read(run / "archive")
        try:
            check_runtime_executables(run, required=True, names={"foldseek_binary"})
            binary = _json(run / FILES["executables"])["executables"]["foldseek_binary"]["path"]
            result = final_su.compute(run, foldseek_binary=binary)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result = final_su.not_computed(exc)
        if before["status"] != "closed":
            result["cutoff_readout"] = before
            if result["status"] == "final_at_cutoff":
                result["status"] = "provisional_cutoff"
        result["readout_runtime"] = {"started_at": started, "finished_at": time.time(),
            "controller_cpu_s": time.process_time() - cpu_started,
            "job_id": os.getenv("SLURM_JOB_ID"), "host": socket.gethostname(),
            "scope": "CPU aggregation and pinned Foldseek; subprocess CPU costs are not included in controller_cpu_s; no GPU generation/evaluation."}
        atomic_json(run / FILES["final_su"], result)
    finally:
        os.close(lock)
    print(json.dumps({"final_su": str(run / FILES["final_su"]), "status": result["status"]}))
    return 0 if result["status"] == "final_at_cutoff" else 3


# ---------------------------------------------------------------------------
# method-receipt (reviewed trex.method-qualification.v1 from actual evidence)
# ---------------------------------------------------------------------------

DEFAULT_CONTROL_SUPPORT = {"stop": True, "extend_current_process_lease": True, "checkpoint_resume": False,
                           "change_running_sample_count": False}


RUNTIME_EVIDENCE_MAX_BYTES = 4096


def runtime_evidence_document(value) -> dict:
    """Validated ``runtime_evidence`` of a method receipt: measured launches only.

    ``observations`` lists actual launches (job, settings, wall/worker GPU-h, outcome); an optional
    ``summary`` states what they imply for lease sizing. Bounded, because it is shown in every
    Planner/Supervisor capability view. Never a gate, never a yield guarantee.
    """
    import math
    if not isinstance(value, dict) or set(value) - {"observations", "summary", "source"}:
        raise PrepareError("runtime evidence must be an object with observations[, summary, source]")
    rows = value.get("observations")
    if not isinstance(rows, list) or not rows:
        raise PrepareError("runtime evidence needs at least one measured launch observation")
    for row in rows:
        gpu_h = row.get("worker_gpu_h") if isinstance(row, dict) else None
        if (isinstance(gpu_h, bool) or not isinstance(gpu_h, (int, float)) or not math.isfinite(gpu_h)
                or gpu_h < 0 or not isinstance(row.get("outcome"), str) or not row["outcome"].strip()
                or not isinstance(row.get("job_id"), str)):
            raise PrepareError("each runtime observation needs job_id, finite worker_gpu_h >= 0 and an outcome")
    if len(json.dumps(value, sort_keys=True)) > RUNTIME_EVIDENCE_MAX_BYTES:
        raise PrepareError(f"runtime evidence exceeds {RUNTIME_EVIDENCE_MAX_BYTES} bytes (it is shown in every prompt)")
    return value


def method_receipt(args) -> int:
    """Write one reviewed method qualification receipt bound to this campaign's identities.

    The receipt only records what a reviewer establishes from actual evidence
    (fixed native->L audit, feedback/restart run); it runs nothing. It binds the
    campaign target profile, the canonical evaluator profile of a verified preflight
    report from this source, the method's qualification source closure
    (``qualification.scopes.method_scope``, including its plugin package), and the
    given runtime files.
    """
    from .methods.resolve import _output_bound
    from .proton.profiles import profile_from_config, profile_digest
    defn = load_definition(args.config)
    family = args.family
    if family not in defn.methods:
        raise PrepareError(f"{family} is not a candidate method of {defn.template['template_id']}")
    out = Path(args.out).expanduser().resolve()
    if out.exists():
        raise PrepareError(f"receipt already exists (never overwritten): {out}")
    reviewer = (args.reviewer or "").strip()
    if not REVIEWER_ID.fullmatch(reviewer) or not (args.rationale or "").strip():
        raise PrepareError("a method receipt needs an explicit reviewer ID and rationale")
    check_target(defn)
    target_profile = build_target_profile(defn)
    report = Path(args.evaluator_report).expanduser().resolve()
    # A method receipt binds the evaluator identity, which is the same for all five drawn models.
    evaluator = check_evaluator({"path": str(report), "sha256": file_sha256(report)}, defn, source_root=REPO_ROOT,
                                canonical_evaluation_attempt_cap_s=float(_decision_value(defn.template["tranche_controller"]["canonical_evaluation_attempt_cap_s"])),
                                all_models=False)
    parameters = _json(args.native_parameters)
    if not isinstance(parameters, dict) or not all(isinstance(r, dict) for r in parameters.values()):
        raise PrepareError("--native-parameters must be a JSON object of parameter rules")
    bound = _json(args.output_bound)
    try:
        _output_bound(family, bound)
    except ValueError as exc:
        raise PrepareError(str(exc)) from None
    control = _json(args.control_support) if args.control_support else DEFAULT_CONTROL_SUPPORT
    evidence = []
    for path in args.evidence or ():
        path = Path(path).expanduser().resolve()
        value = _json(path)
        if args.status == "qualified" and value.get("status") not in {"passed", "complete"}:
            raise PrepareError(f"evidence {path} is not a passed/complete receipt")
        evidence.append({"path": str(path), "sha256": file_sha256(path), "status": value.get("status")})
    if args.status == "qualified" and not evidence:
        raise PrepareError("status=qualified needs at least one passed evidence receipt")
    runtime = {}
    for path in args.runtime_file or ():
        path = Path(path).expanduser().resolve()
        runtime[str(path)] = file_sha256(path)
    if not runtime:
        raise PrepareError("at least one --runtime-file (the executed native runtime/config) is required")
    packages = defn.methods[family].get("plugin_packages", ())
    from .qualification import receipts as qualification_receipts
    from .qualification.scopes import method_scope
    roots, data = method_scope(REPO_ROOT, family, plugin_packages=packages)
    try:
        sources, source_closure = qualification_receipts.bind(REPO_ROOT, roots, data)
    except ValueError as exc:
        raise PrepareError(f"method source closure for {family}: {exc}") from None
    receipt = {"schema": METHOD_RECEIPT_SCHEMA, "status": args.status, "method_family": family,
               "scope": args.scope or f"{defn.template['template_id']} qualification reviewed from actual evidence",
               "target_profile_sha256": digest(target_profile),
               "evaluator_profile_sha256": digest(evaluator["profile"]),
               "native_sources": sources, "source_closure": source_closure,
               "runtime_files": runtime, "native_parameters": parameters,
               "output_bound_semantics": bound, "control_support": control, "evidence": evidence,
               "reviewer": reviewer, "rationale": args.rationale.strip(), "created_at": time.time(),
               "host": socket.gethostname(), "source_git_head": _git(REPO_ROOT, "rev-parse", "HEAD").decode().strip(),
               "experimental_phenotype": "unmeasured"}
    if args.length_domain:
        receipt["length_domain"] = {"minimum": args.length_domain[0], "maximum": args.length_domain[1]}
    # Measured runtime/yield evidence and written limitations travel with the receipt and are
    # shown to the Planner/Supervisor (lease sizing, expected yield); they never change a gate.
    if getattr(args, "runtime_evidence", None):
        receipt["runtime_evidence"] = runtime_evidence_document(_json(args.runtime_evidence))
    limitations = [str(x).strip() for x in (getattr(args, "limitation", None) or ())]
    if any(len(x) < 10 or len(x) > 400 for x in limitations):
        raise PrepareError("each --limitation must be a written statement of 10-400 characters")
    if limitations:
        receipt["limitations"] = limitations
    decisions = []
    for path in getattr(args, "budget_decision", None) or ():
        value = _json(Path(path).expanduser().resolve())
        decisions.extend(value if isinstance(value, list) else [value])
    if decisions:
        receipt["budget_decisions"] = decisions
    from .methods.official_defaults import view as official_view
    observation_profile = defn.campaign.execution.canonical_observation_profile
    if official_view(family, mcts_default=defn.campaign.execution.complexa_mcts_initial_default,
                     observation_profile=observation_profile) is not None:
        receipt["official_defaults"] = official_view(
            family, mcts_default=defn.campaign.execution.complexa_mcts_initial_default,
            observation_profile=observation_profile)
    problems = official_default_problems(defn, family, receipt) if defn.methods[family]["lane"] == "core" else []
    receipt["official_default_containment"] = {"status": "contained" if not problems else "not_contained",
                                               "problems": problems}
    if args.status == "qualified" and problems:
        raise PrepareError(["A qualified receipt's domain must contain the official and initial defaults "
                            "(or record a budget_decision with evidence):"] + problems)
    if family == "proton_pottsmpnn_redesign":
        receipt["solver_profile_sha256"] = profile_digest(profile_from_config(defn.template["proton"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, receipt)
    print(json.dumps({"receipt": str(out), "sha256": file_sha256(out), "status": args.status,
                      "registry_entry": {"path": str(out), "sha256": file_sha256(out)}}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# profile (identity that qualification receipts must bind)
# ---------------------------------------------------------------------------

def profile(args) -> int:
    from .schemas import to_jsonable
    defn = load_definition(args.config)
    target = check_target(defn)
    target_profile = build_target_profile(defn)
    out = {"target_id": defn.constraint.target_id, "target_profile_sha256": digest(target_profile),
           "target_constraint_sha256": digest(to_jsonable(defn.constraint)),
           "structure_sha256": target["structure"]["sha256"], "context_sha256": target["context"]["context_sha256"],
           "meaning": "method/observation qualification receipts for this campaign must bind target_profile_sha256"}
    if args.evaluator_report:
        report = _json(args.evaluator_report)
        from .execution.tranche_controller import evaluator_profile
        out["evaluator_profile_sha256"] = digest(evaluator_profile(report))
    if args.write_target_profile:
        atomic_json(Path(args.write_target_profile), target_profile)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_parsers(commands) -> None:
    p = commands.add_parser("prepare", help="prepare a source-frozen run; --certify opts into qualification and review")
    p.add_argument("--config", type=Path, required=True, help="checked-in campaign YAML (trex.campaign)")
    p.add_argument("--receipts", "--runtime-registry", dest="receipts", type=Path, required=True,
                   help="Runtime bindings and execution contracts; historical receipt registry also accepted")
    p.add_argument("--certify", action="store_true",
                   help="Require qualification/acceptance receipts and explicit human approval (optional)")
    p.add_argument("--installation-profile", type=Path, required=True,
                   help="operator installation env file (backend paths; no run-owned variables)")
    p.add_argument("--run-id", required=True)
    where = p.add_mutually_exclusive_group(required=True)  # no built-in run location
    where.add_argument("--runs-root", type=Path,
                       help="directory that receives <run-id>; production: the campaign run.archive_root")
    where.add_argument("--run-root", type=Path, help="explicit run directory; production must match the configured archive root")
    p.add_argument("--dry-run", action="store_true",
                   help="allow a scratch run directory; never submits, never approves")
    p.add_argument("--worker-gpus", help="worker GPU indices, e.g. 0,1,2,3 (default: run.worker_gpus); exclude the LLM GPU")
    p.add_argument("--llm-gpu", default=None,
                   help="GPU that serves a local model (vLLM profiles; default: run.llm_gpu); omit for Claude profiles")
    p.add_argument("--max-wall-h", type=float, help="wall override; campaign_yaml_v1 otherwise uses run.max_wall_hours")
    p.add_argument("--worker-budget-gpu-h", type=float, help="GPU-h ceiling override; campaign_yaml_v1 otherwise derives worker count x wall")
    p.add_argument("--provider-max-attempts", type=int, help="required LLM provider call ceiling")
    p.add_argument("--seed", type=int, help="campaign seed (default: run.seed)")
    p.add_argument("--cpus-per-task", type=int, help="required Slurm CPUs (also the CPU-h basis)")
    p.add_argument("--mem-gb", type=int, help="required Slurm memory (GB)")
    p.add_argument("--account", help="required Slurm account")
    p.add_argument("--partition", help="required Slurm partition")
    p.add_argument("--gpu-type", default="h100")
    p.add_argument("--l-attempt-cap-s", type=float, help="override the template L attempt cap (recorded)")
    p.add_argument("--require-method", action="append", help="fail unless this method has a valid execution contract (plus receipt with --certify)")
    p.add_argument("--allow-dirty-checkout", action="store_true")
    p.add_argument("--python", default=sys.executable, help="controller Python used by the run")
    p.set_defaults(command_handler=prepare)

    a = commands.add_parser("approve", help="review a prepared run (explicit reviewer) and activate it")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--reviewer", required=True)
    a.add_argument("--note")
    a.set_defaults(command_handler=approve)

    v = commands.add_parser("verify-run", help="(internal) validate a run inside its frozen source")
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--stage", choices=("draft", "approved", "launch", "drain", "export"), required=True)
    v.set_defaults(command_handler=verify_run)

    d = commands.add_parser("drain", help="POST: drain admitted canonical L of a stopped run before export")
    d.add_argument("--run", type=Path, required=True)
    d.add_argument("--worker-gpus", required=True)
    d.add_argument("--max-wall-h", type=float, required=True)
    d.set_defaults(command_handler=drain)

    ds = commands.add_parser("drain-status", help="POST: exit 0 only if the run's latest drain receipt is drained")
    ds.add_argument("--run", type=Path, required=True)
    ds.set_defaults(command_handler=drain_status)

    ro = commands.add_parser("readout", help="CPU accounting of a settled allocation cutoff, without extra GPU work")
    ro.add_argument("--run", type=Path, required=True)
    ro.set_defaults(command_handler=readout)


def add_receipt_parsers(commands) -> None:
    """``method-receipt`` and ``profile`` (registered under ``trex campaign``)."""
    r = commands.add_parser("method-receipt", help="write a reviewed method qualification receipt from evidence")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--family", required=True)
    r.add_argument("--evaluator-report", type=Path, required=True,
                   help="canonical L preflight af2_refilter_result.json from this source")
    r.add_argument("--status", choices=("qualified", "qualification_only"), required=True)
    r.add_argument("--native-parameters", type=Path, required=True, help="JSON qualified parameter domain")
    r.add_argument("--output-bound", type=Path, required=True, help="JSON output_bound_semantics")
    r.add_argument("--control-support", type=Path)
    r.add_argument("--length-domain", type=int, nargs=2, metavar=("MIN", "MAX"))
    r.add_argument("--evidence", type=Path, action="append", help="passed audit/run receipt (repeat)")
    r.add_argument("--runtime-file", type=Path, action="append", help="executed runtime/config file (repeat)")
    r.add_argument("--budget-decision", type=Path, action="append",
                   help="recorded budget decision JSON ({parameter, decision_id, decided_by, rationale, "
                        "evidence:[{path, sha256}]}) for a domain narrower than an official default (repeat)")
    r.add_argument("--scope")
    r.add_argument("--runtime-evidence", type=Path,
                   help="JSON {observations:[{job_id, worker_gpu_h, outcome, ...}], summary}: measured launches")
    r.add_argument("--limitation", action="append", help="written limitation shown with the capability (repeat)")
    r.add_argument("--reviewer", required=True)
    r.add_argument("--rationale", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.set_defaults(command_handler=method_receipt)

    f = commands.add_parser("profile", help="print the target/evaluator identity receipts must bind")
    f.add_argument("--config", type=Path, required=True)
    f.add_argument("--evaluator-report", type=Path)
    f.add_argument("--write-target-profile", type=Path)
    f.set_defaults(command_handler=profile)
