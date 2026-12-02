"""Immutable per-campaign strict values and exact recorded policy bindings.

New authored declarations resolve current packaged defaults once; frozen current
policies and measured output bindings stay exact. No environment/global rebinding.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files
import math
import hashlib
import json

from .configuration_yaml import load_yaml

RESOURCE = "data/config/evaluation/structural_baseline.yaml"
LEGACY_NEAR_MISS_MAX_HARD_FAIL_MARGIN_MULTIPLIER = 10.0
OPERATORS = {"pLDDT": "ge", "iPAE": "le", "binder_scRMSD": "lt"}
SUPPORTED_RMSD = frozenset({"target_aligned_binder_CA_RMSD_A", "binder_cofold_self_aligned_CA_RMSD_A"})


def _number(value, *, positive=False):
    if isinstance(value, dict) and set(value) == {"numerator", "denominator"}:
        numerator = _number(value["numerator"])
        denominator = _number(value["denominator"], positive=True)
        value = numerator / denominator
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError("Evaluation policy requires finite nonnegative numbers (positive for margins/denominators)")
    return float(value)


@dataclass(frozen=True)
class AxisPolicy:
    name: str
    threshold: float
    operator: str
    near_pass_margin: float

    @property
    def direction(self):
        return "increase" if self.operator == "ge" else "decrease"


@dataclass(frozen=True)
class StructuralBaseline:
    axes: tuple[AxisPolicy, ...]
    near_miss_max_hard_fail_margin_multiplier: float
    rmsd_definitions: tuple[tuple[str, str], ...]
    #: Profiles whose resolved policy uses another multiplier than the shared one.
    near_miss_multiplier_by_profile: tuple[tuple[str, float], ...] = ()

    @classmethod
    def parse(cls, data):
        if (not isinstance(data, dict) or set(data) != {
                "schema", "axes", "near_miss_max_hard_fail_margin_multiplier",
                "near_miss_max_hard_fail_margin_multiplier_by_profile", "rmsd_definitions"}
                or data["schema"] != "trex.structural-baseline"):
            raise ValueError("Unknown structural baseline schema/fields")
        axes = data["axes"]
        if not isinstance(axes, dict) or set(axes) != set(OPERATORS):
            raise ValueError("Structural baseline requires exactly the supported strict axes")
        parsed = []
        for name, operator in OPERATORS.items():
            axis = axes[name]
            if (not isinstance(axis, dict) or set(axis) != {"threshold", "operator", "near_pass_margin"}
                    or axis["operator"] != operator):
                raise ValueError(f"Unsupported structural comparison for {name}")
            parsed.append(AxisPolicy(name, _number(axis["threshold"]), operator,
                                    _number(axis["near_pass_margin"], positive=True)))
        definitions = data["rmsd_definitions"]
        if (not isinstance(definitions, dict) or set(definitions) != {
                "canonical_af2_target_aligned", "canonical_af2_binder_aligned",
                "canonical_af2_structural_target_aligned"}
                or any(not isinstance(v, str) or v not in SUPPORTED_RMSD
                       for v in definitions.values())):
            raise ValueError("Unsupported RMSD profiles/implementations")
        from .campaign_profiles import implemented_rmsd_definition
        for profile, definition in definitions.items():
            if definition != implemented_rmsd_definition(profile):
                raise ValueError(f"RMSD definition does not match implemented evaluator: {profile}")
        by_profile = data["near_miss_max_hard_fail_margin_multiplier_by_profile"]
        if not isinstance(by_profile, dict) or set(by_profile) - set(definitions):
            raise ValueError("Near-miss multipliers name unknown observation profiles")
        return cls(tuple(parsed), _number(data["near_miss_max_hard_fail_margin_multiplier"], positive=True),
                   tuple(definitions.items()),
                   tuple(sorted((p, _number(v, positive=True)) for p, v in by_profile.items())))


@lru_cache(maxsize=1)
def baseline() -> StructuralBaseline:
    """One installed/frozen resource; no development-path or environment fallback."""
    return StructuralBaseline.parse(load_yaml(files("trex").joinpath(RESOURCE).read_bytes()))




@lru_cache(maxsize=1)
def legacy_baseline() -> StructuralBaseline:
    """Rows without a bound policy use the single-axis near-miss exception multiplier."""
    return replace(baseline(), near_miss_max_hard_fail_margin_multiplier=
                   LEGACY_NEAR_MISS_MAX_HARD_FAIL_MARGIN_MULTIPLIER)


@dataclass(frozen=True)
class ResolvedEvaluationPolicy:
    """A numerical policy bound to an implemented metric/alignment profile."""
    observation_profile: str
    values: StructuralBaseline

    def document(self):
        body = {'schema': 'trex.resolved-evaluation-policy',
                'observation_profile': self.observation_profile,
                'rmsd_definition': dict(self.values.rmsd_definitions)[self.observation_profile],
                'axes': {a.name: {'threshold': a.threshold, 'operator': a.operator,
                                  'near_pass_margin': a.near_pass_margin} for a in self.values.axes},
                'near_miss_max_hard_fail_margin_multiplier': self.values.near_miss_max_hard_fail_margin_multiplier}
        return {**body, 'sha256': hashlib.sha256(_encoded(body)).hexdigest()}


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def thresholds(values=None):
    return {a.name: (a.threshold, a.direction) for a in (values or baseline()).axes}


def margins(values=None):
    return {a.name: a.near_pass_margin for a in (values or baseline()).axes}


def resolve(profile, strict_thresholds=None):
    values = baseline()
    if profile not in dict(values.rmsd_definitions):
        raise ValueError('Unknown canonical observation profile for evaluation policy')
    multiplier = dict(values.near_miss_multiplier_by_profile).get(profile)
    if multiplier is not None:
        values = replace(values, near_miss_max_hard_fail_margin_multiplier=multiplier)
    if strict_thresholds is not None:
        if not isinstance(strict_thresholds, dict) or set(strict_thresholds) - set(OPERATORS):
            raise ValueError('strict_thresholds accepts only pLDDT, iPAE and binder_scRMSD')
        selected = {name: _number(value) for name, value in strict_thresholds.items()}
        if selected.get('pLDDT', 0) > 100 or selected.get('iPAE', 0) > 31.75 / 31:
            raise ValueError('Strict confidence thresholds exceed their metric ranges')
        values = replace(values, axes=tuple(replace(a, threshold=selected.get(a.name, a.threshold))
                                            for a in values.axes))
    return ResolvedEvaluationPolicy(profile, values)


def from_document(document):
    """Validate an immutable recorded definition, never reinterpret its identity."""
    if not isinstance(document, dict):
        raise ValueError('Frozen evaluation policy must be an object')
    profile = document.get('observation_profile')
    axes = document.get('axes')
    if not isinstance(axes, dict) or set(axes) != set(OPERATORS):
        raise ValueError('Frozen evaluation policy requires all strict axes')
    if any(not isinstance(axes[n], dict) or set(axes[n]) != {
            'threshold', 'operator', 'near_pass_margin'} or axes[n]['operator'] != op
           for n, op in OPERATORS.items()):
        raise ValueError('Unsupported structural comparison in frozen evaluation policy')
    policy = resolve(profile, {n: axes[n]['threshold'] for n in OPERATORS})
    # The recorded multiplier distinguishes near-miss classifications made under
    # different policies. Its hash, fixed margins and metric definitions stay exact.
    policy = replace(policy, values=replace(policy.values,
        near_miss_max_hard_fail_margin_multiplier=_number(
            document.get('near_miss_max_hard_fail_margin_multiplier'), positive=True)))
    if _encoded(document) != _encoded(policy.document()):
        raise ValueError('Frozen evaluation policy hash, margins or metric definition differs')
    return policy


def validate_binding(config, profile):
    """Resolve an authored declaration; preserve an explicit current binding exactly."""
    policy = (from_document(config['resolved_evaluation_policy'])
              if 'resolved_evaluation_policy' in config else resolve(profile))
    if (policy.observation_profile != profile or ('resolved_evaluation_policy' in config
            and config.get('observation_profile') != profile)):
        raise ValueError('Frozen evaluation policy differs from the selected implemented profile')
    return policy


RECORD_POLICY = 'evaluation_policy'




def is_default(policy):
    """Whether no policy was supplied; resolved current defaults remain bound."""
    return policy is None



def record_binding(policy):
    """Every supplied current policy is recorded, including packaged defaults."""
    return {} if policy is None else {
        RECORD_POLICY: _encoded(policy.document()).decode()}


@lru_cache(maxsize=256)
def _record_document(raw):
    return from_document(json.loads(raw))


def record_definition(record):
    bins = (record.get('bins') if isinstance(record, dict) else getattr(record, 'bins', None)) or {}
    raw = bins.get(RECORD_POLICY)
    return None if raw is None else _record_document(raw)


def record_policy(record):
    definition = record_definition(record)
    return legacy_baseline() if definition is None else definition.values


def records_policy(records, policy=None):
    definition = policy if isinstance(policy, ResolvedEvaluationPolicy) else None
    selected = definition.values if definition else policy
    for record in records:
        bins = (record.get('bins') if isinstance(record, dict) else getattr(record, 'bins', None)) or {}
        metrics = (record.get('metrics') if isinstance(record, dict) else getattr(record, 'metrics', None)) or {}
        if RECORD_POLICY not in bins and not any(n in metrics for n in OPERATORS):
            continue  # Unmeasured native/failure rows carry no conflicting classification.
        recorded = record_definition(record)
        if recorded is not None:
            if definition is not None and definition != recorded:
                raise ValueError('Cannot combine results qualified under different evaluation policies')
            definition = recorded
        values = record_policy(record)
        if selected is None:
            selected = values
        elif selected != values:
            raise ValueError('Cannot combine results qualified under different evaluation policies')
    return selected or baseline()


def prompt_thresholds(message, policy):
    """Restate the baseline strict-gate clauses with the policy thresholds, not unrelated native knobs."""
    if policy is None or policy.values.axes == baseline().axes:
        return message
    p, i, r = (format(a.threshold, '.17g') for a in policy.values.axes)
    return (message.replace('pLDDT >= 90,\nnormalized whole-target iPAE <= 7/31, and scRMSD < 1.5 A.',
                            f'pLDDT >= {p},\nnormalized whole-target iPAE <= {i}, and scRMSD < {r} A.')
            .replace('Official strict gate is pLDDT >= 90, iPAE <= 7/31, binder_scRMSD < 1.5.',
                     f'Selected strict gate is pLDDT >= {p}, iPAE <= {i}, binder_scRMSD < {r}.')
            .replace('scRMSD exactly 1.5 is still nonstrict', f'scRMSD exactly {r} is still nonstrict'))


def archive_policy(archive):
    """Read the archive's own frozen declaration, never an ambient environment."""
    active = getattr(archive, '_sequence_tranche_controller', None)
    if active is not None and hasattr(active, 'evaluation_policy'):
        return active.evaluation_policy
    from pathlib import Path
    root = getattr(archive, 'root', None)
    if root is None:
        return None  # An in-memory reader has no frozen per-run declaration.
    path = Path(root) / 'tranche_controller_config.json'
    if path.is_file():
        config = json.loads(path.read_text())
        if 'resolved_evaluation_policy' not in config or 'observation_profile' not in config:
            raise ValueError('Frozen controller config lacks its current evaluation policy binding')
        return validate_binding(config, config['observation_profile'])
    return None


def validate_worker_binding(profile, config_path):
    """Explicit worker-bound config; no ambient selection or mutable globals."""
    if not config_path:
        return resolve(profile)
    from pathlib import Path
    config = json.loads(Path(config_path).read_text())
    if 'resolved_evaluation_policy' not in config:
        raise ValueError('Worker controller config lacks its current evaluation policy binding')
    return validate_binding(config, profile)
