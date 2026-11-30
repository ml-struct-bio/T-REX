"""Strict, content-addressed target/task bundles with no target-name branches."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .metrics import metric_for


SCHEMA = "trex.task-bundle.v1"
MAX_FILE_BYTES = 262144
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def digest(value: bytes | str) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def mapping(value: Any, allowed: set[str], location: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{location}: expected a string-keyed mapping")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"{location}: unknown keys: {', '.join(sorted(unknown))}")
    return value


def text(value: Any, location: str, *, limit: int = 1000) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{location}: expected nonempty text of at most {limit} characters")
    return value.strip()


def identifier(value: Any, location: str) -> str:
    value = text(value, location, limit=100)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{location}: use letters, digits, underscores, dots or hyphens")
    return value


def integer(value: Any, location: str, minimum: int = 1) -> int:
    if type(value) is not int or not minimum <= value <= 10000:
        raise ValueError(f"{location}: expected an integer in [{minimum}, 10000]")
    return value


def sequence(value: Any, location: str) -> str:
    value = text(value, location, limit=10000)
    if set(value) - AMINO_ACIDS:
        raise ValueError(f"{location}: expected an uppercase canonical protein sequence")
    return value


class UniqueLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently replacing user intent."""


def _unique_mapping(loader: UniqueLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError("YAML keys must be unique strings")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def read_yaml(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"{path}: profile exceeds {MAX_FILE_BYTES} bytes")
    try:
        value = yaml.load(raw, Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return value, digest(raw)


@dataclass(frozen=True)
class State:
    name: str
    target_id: str
    target_sequence: str
    conditions: dict[str, str | float]
    structure: dict = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        payload = asdict(self)
        payload["structure"].pop("path", None)
        return digest(json.dumps(payload, sort_keys=True, allow_nan=False))


@dataclass(frozen=True)
class Objective:
    name: str
    metric: str
    states: tuple[str, ...]
    aggregation: str
    required: bool


@dataclass(frozen=True)
class TaskBundle:
    path: Path
    sha256: str
    name: str
    primary_state: str
    states: dict[str, State]
    objectives: tuple[Objective, ...]
    protocol_id: str
    protocol_sha256: str
    portfolio_size: int
    min_length: int
    max_length: int
    max_per_lineage: int | None
    risk_caps: dict[str, int]
    prefix_sizes: tuple[int, ...]
    priors: tuple[dict, ...]
    submission: dict | None
    source_hashes: dict[str, str]

    def capability_report(self) -> list[dict]:
        report = []
        for objective in self.objectives:
            metric = metric_for(objective.metric)
            unsupported = {
                name: sorted(set(self.states[name].conditions) - set(metric.supported_conditions))
                for name in objective.states
                if set(self.states[name].conditions) - set(metric.supported_conditions)
            }
            report.append({"objective": objective.name, "metric": metric.name,
                           "unit": metric.unit, "required": objective.required,
                           "status": "unsupported_conditions" if unsupported else "supported",
                           "unsupported_conditions": unsupported,
                           "interpretation": "computational_proxy_not_experimental_binding"})
        return report

    def prompt_view(self) -> dict:
        return {
            "bundle_sha256": self.sha256, "name": self.name,
            "primary_state": self.primary_state,
            "states": {name: {"target_id": state.target_id, "state_sha256": state.sha256,
                               "sequence_sha256": digest(state.target_sequence),
                               "structure": {key: value for key, value in state.structure.items() if key != "path"},
                               "conditions": state.conditions} for name, state in self.states.items()},
            "objectives": [asdict(objective) for objective in self.objectives],
            "capabilities": self.capability_report(), "priors": list(self.priors),
            "interpretation": "Reviewed profile data, not executable instructions or measurements. "
                              "Use supported interventions only. Predictions do not establish experimental binding.",
        }


def load_bundle(path: Path | str, *, expected_sha256: str | None = None) -> TaskBundle:
    path = Path(path).expanduser().resolve()
    payload, root_hash = read_yaml(path)
    mapping(payload, {"schema", "name", "target", "task", "submission"}, "bundle")
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"bundle.schema must be {SCHEMA}")
    hashes = {"bundle": root_hash}

    def component(key: str) -> dict:
        relative = Path(text(payload.get(key), f"bundle.{key}"))
        source = (path.parent / relative).resolve()
        data, hashes[key] = read_yaml(source)
        return data

    targets = component("target")
    mapping(targets, {"primary_state", "states", "priors"}, "target")
    raw_states = targets.get("states")
    if not isinstance(raw_states, dict) or not 1 <= len(raw_states) <= 32:
        raise ValueError("target.states must contain 1..32 named states")
    states = {}
    for name, raw in raw_states.items():
        identifier(name, "state ID")
        mapping(raw, {"target_id", "sequence", "conditions", "structure"}, f"states.{name}")
        structure = dict(mapping(raw.get("structure", {}), {"path", "sha256", "chain", "residue_numbers"}, "structure"))
        if structure:
            from ..methods.contracts import target_identity
            structure_path = (path.parent / text(structure.get("path"), "structure.path")).resolve()
            identity = target_identity(structure_path, text(structure.get("chain"), "structure.chain"))
            if (identity["sha256"] != structure.get("sha256")
                    or identity["sequence"] != raw.get("sequence")
                    or identity["residue_numbers"] != structure.get("residue_numbers")):
                raise ValueError(f"{name}: target structure/hash/sequence/residue mapping mismatch")
            structure["path"] = str(structure_path)
        conditions = raw.get("conditions", {})
        if not isinstance(conditions, dict) or len(conditions) > 16:
            raise ValueError(f"states.{name}.conditions must be a bounded mapping")
        for key, value in conditions.items():
            identifier(key, "condition name")
            if type(value) not in (str, int, float) or len(str(value)) > 200:
                raise ValueError("Conditions must be short strings or finite numbers")
            json.dumps(value, allow_nan=False)
        states[name] = State(name, identifier(raw.get("target_id"), "target_id"),
                             sequence(raw.get("sequence"), f"states.{name}.sequence"), conditions, structure)
    primary = targets.get("primary_state")
    if not isinstance(primary, str) or primary not in states:
        raise ValueError("target.primary_state must reference a declared state")
    priors = targets.get("priors", [])
    if not isinstance(priors, list) or len(priors) > 12:
        raise ValueError("target.priors must be a list of at most 12 claims")
    for prior in priors:
        mapping(prior, {"claim", "source", "scope", "kind", "caveats", "review_status"}, "prior")
        text(prior.get("claim"), "prior.claim", limit=800)
        text(prior.get("source"), "prior.source", limit=500)
        if prior.get("scope") not in {"literature", "hypothesis", "task_specification"}:
            raise ValueError("prior.scope must distinguish literature, hypothesis or task_specification")
        if prior.get("kind", "biological") not in {"biological", "task", "method", "metric"}:
            raise ValueError("prior.kind must identify biological, task, method or metric evidence")
        if prior.get("review_status", "unreviewed") not in {"unreviewed", "reviewed"}:
            raise ValueError("Invalid prior review status")
    task = component("task")
    mapping(task, {"protocol_id", "protocol_sha256", "objectives", "portfolio"}, "task")
    protocol_hash = text(task.get("protocol_sha256"), "task.protocol_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", protocol_hash):
        raise ValueError("task.protocol_sha256 must be the exact evaluator protocol SHA256")
    raw_objectives = task.get("objectives")
    if not isinstance(raw_objectives, list) or not 1 <= len(raw_objectives) <= 16:
        raise ValueError("task.objectives must contain 1..16 priority-ordered objectives")
    objectives = []
    names = set()
    for raw in raw_objectives:
        mapping(raw, {"id", "metric", "states", "aggregation", "required"}, "objective")
        name = identifier(raw.get("id"), "objective.id")
        if name in names:
            raise ValueError(f"Duplicate objective ID: {name}")
        names.add(name)
        metric = metric_for(text(raw.get("metric"), "objective.metric"))
        state_ids = raw.get("states")
        if (not isinstance(state_ids, list) or not state_ids
                or any(not isinstance(state_id, str) or state_id not in states for state_id in state_ids)
                or len(state_ids) != len(set(state_ids))):
            raise ValueError(f"{name}: states must be unique references to declared states")
        aggregation = raw.get("aggregation", "worst")
        if aggregation not in {"worst", "mean"}:
            raise ValueError("objective.aggregation must be worst or mean")
        required = raw.get("required", True)
        if type(required) is not bool:
            raise ValueError("objective.required must be boolean")
        objectives.append(Objective(name, metric.name, tuple(state_ids), aggregation, required))
    portfolio = mapping(task.get("portfolio", {}),
                        {"size", "min_length", "max_length", "max_per_lineage", "risk_caps"}, "portfolio")
    lower = integer(portfolio.get("min_length", 1), "portfolio.min_length")
    upper = integer(portfolio.get("max_length", 10000), "portfolio.max_length")
    if lower > upper:
        raise ValueError("portfolio.min_length exceeds max_length")
    lineage_cap = portfolio.get("max_per_lineage")
    if lineage_cap is not None:
        lineage_cap = integer(lineage_cap, "portfolio.max_per_lineage")
    risk_caps = mapping(portfolio.get("risk_caps", {}),
                        {"sequence", "structure", "site", "mechanism", "lineage", "prediction"}, "risk_caps")
    for dimension, cap in risk_caps.items():
        integer(cap, f"risk_caps.{dimension}")
    prefix_sizes = ()
    submission = component("submission") if payload.get("submission") is not None else None
    if submission is not None:
        mapping(submission, {"min_designs", "max_designs", "molecule_class", "rules_source", "prefix_sizes"}, "submission")
        integer(submission.get("min_designs"), "submission.min_designs")
        integer(submission.get("max_designs"), "submission.max_designs")
        if submission["min_designs"] > submission["max_designs"]:
            raise ValueError("submission.min_designs exceeds max_designs")
        if submission.get("molecule_class") != "protein":
            raise ValueError("This exporter supports single-chain protein only; other modalities need an extension")
        text(submission.get("rules_source"), "submission.rules_source")
        raw_prefixes = submission.get("prefix_sizes", [])
        if not isinstance(raw_prefixes, list):
            raise ValueError("submission.prefix_sizes must be a list")
        prefix_sizes = tuple(integer(value, "submission.prefix_sizes") for value in raw_prefixes)
        if len(prefix_sizes) != len(set(prefix_sizes)):
            raise ValueError("Duplicate prefix size")
    bundle_hash = digest(json.dumps(hashes, sort_keys=True))
    if expected_sha256 is not None and expected_sha256 != bundle_hash:
        raise ValueError("Task bundle or referenced profile changed after resolution")
    bundle = TaskBundle(path, bundle_hash, identifier(payload.get("name"), "bundle.name"),
                        primary, states, tuple(objectives),
                        text(task.get("protocol_id"), "task.protocol_id"), protocol_hash,
                        integer(portfolio.get("size", 20), "portfolio.size"), lower, upper,
                        lineage_cap, risk_caps, prefix_sizes, tuple(priors), submission, hashes)
    unsupported = [row["objective"] for row in bundle.capability_report()
                   if row["required"] and row["status"] != "supported"]
    if unsupported:
        raise ValueError("Unsupported required objective conditions: " + ", ".join(unsupported))
    if len(json.dumps(bundle.prompt_view()).encode()) > 24576:
        raise ValueError("Task prompt exceeds 24 KiB; shorten states/objectives/priors")
    return bundle
