"""Declarative setup/search space on the existing, optional BackendAdapter API.

The operator still supplies native input/output translation. No method can become
scientifically qualified just by supplying metadata or finding an executable.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import inspect
import json
import math
import re
from functools import partial
from .backend_contracts import (validate_target_support, check_target_support,
                                receipt_from_environment, verify_qualification)
from pathlib import Path

from .backend_extensions import (
    BackendAdapter, validate_backend_adapter, validate_backend_command,
    validate_extension_records,
)
from .methods.capability import Capability, _allowed_category, _numeric_param_value, normalize_category


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validate_settings(capability, settings):
    """Check a not-yet-registered adapter without changing global registry state."""
    normalized, reasons = {}, []
    for name, value in settings.items():
        bounds = capability.allowed_params.get(name)
        if bounds is None:
            reasons.append(f'unknown_param:{name}')
        elif isinstance(bounds, tuple):
            try:
                number = _numeric_param_value(capability, name, value)
            except ValueError as exc:
                reasons.append(str(exc))
                continue
            if not bounds[0] <= number <= bounds[1]:
                reasons.append(f'out_of_range:{name}')
            normalized[name] = number
        elif not _allowed_category(value, bounds):
            reasons.append(f'not_allowed_value:{name}')
        else:
            normalized[name] = normalize_category(value, bounds)
    return normalized, reasons


def load_manifest(path):
    data = json.loads(Path(path).read_text())
    fields = {'schema', 'family', 'role', 'runtime_bucket_id', 'cost_class', 'notes',
              'setup', 'parameters', 'work_budget', 'execution', 'advisory_scores',
              'target_support', 'evidence_kind', 'qualification', 'source_revision', 'length_range', 'requires_exact_binder_length'}
    if not isinstance(data, dict) or data.get('schema') not in {'trex.backend-manifest.v1', 'trex.backend-manifest.v2', 'trex.native-method.v1'} or set(data) - fields:
        raise ValueError('Invalid backend manifest schema or unknown fields')
    if not isinstance(data.get('setup'), dict) or not isinstance(data.get('parameters'), dict):
        raise ValueError('setup and parameters must be objects')
    if data["schema"] != "trex.backend-manifest.v1":
        if not data.get("target_support"):
            raise ValueError("Explicit target_support is required")
        validate_target_support(data["target_support"])
        if data.get("evidence_kind") not in {"native_diagnostic", "independent_evaluation"}:
            raise ValueError("Explicit evidence_kind is required")
        if data["evidence_kind"] == "independent_evaluation" and data["role"] != "refilter":
            raise ValueError("Independent evaluations must be refilters")
    if data["schema"] == "trex.backend-manifest.v2":
        qualification = data.get("qualification", {})
        if (set(qualification) != {"receipt_env"} or not isinstance(qualification["receipt_env"], str)
                or not re.fullmatch(r"TREX_[A-Z0-9_]+_QUALIFICATION", qualification["receipt_env"])):
            raise ValueError("qualification must declare an operator receipt_env")
    exact = data.get("requires_exact_binder_length", False)
    if type(exact) is not bool or (exact and data.get("role") != "generator"):
        raise ValueError("requires_exact_binder_length must be a boolean generator setting")
    if data["schema"] == "trex.native-method.v1":
        if not re.fullmatch("[0-9a-f]{40}", data.get("source_revision", "")):
            raise ValueError("Native upstream revision must be an immutable commit")
    if exact or data["schema"] == "trex.native-method.v1":
        limits = data.get("length_range", [])
        if len(limits) != 2 or any(type(n) is not int for n in limits) or not 1 <= limits[0] <= limits[1]:
            raise ValueError("Invalid native binder length range")
    # Forbid NaN/Infinity throughout an operator specification as well as outputs.
    json.dumps(data, allow_nan=False)
    ranges, defaults, integers = {}, {}, set()
    for name, spec in data['parameters'].items():
        if not isinstance(spec, dict) or set(spec) - {'type', 'min', 'max', 'values', 'default'}:
            raise ValueError(f'Invalid parameter definition: {name}')
        kind = spec.get('type')
        if kind in {'integer', 'number'}:
            low, high = spec.get('min'), spec.get('max')
            if (any(type(x) not in (int, float) or not math.isfinite(x) for x in (low, high))
                    or low > high or (kind == 'integer' and any(int(x) != x for x in (low, high)))):
                raise ValueError(f'Invalid numeric bounds: {name}')
            ranges[name] = (low, high)
            if kind == 'integer':
                integers.add(name)
        elif kind == 'enum':
            values = spec.get('values')
            if not isinstance(values, list) or not values or any(type(x) not in (str, bool, int, float) for x in values):
                raise ValueError(f'Invalid enum: {name}')
            ranges[name] = values
        else:
            raise ValueError(f'Unknown parameter type: {name}')
        if 'default' in spec:
            defaults[name] = spec['default']
            if kind == 'integer' and type(defaults[name]) is not int:
                raise ValueError(f'Integer default required: {name}')
    work = data.get('work_budget', {})
    execution = data.get('execution', {})
    if not isinstance(work, dict) or set(work) != {'parameters', 'cap'}:
        raise ValueError('work_budget requires parameters and cap')
    if not isinstance(work['parameters'], list) or any(k not in integers or k not in defaults for k in work['parameters']):
        raise ValueError('Work parameters require integer ranges and explicit defaults')
    if type(work['cap']) is not int or work['cap'] < 1:
        raise ValueError('Work cap must be a positive integer')
    if not isinstance(execution, dict) or set(execution) - {'hard_ceiling_seconds', 'incremental_parse_interval_seconds'}:
        raise ValueError('Invalid execution controls')
    if type(execution.get('hard_ceiling_seconds', 7200)) is not int:
        raise ValueError('Hard ceiling must be integer seconds')
    return data, ranges, defaults, integers


def adapter_from_manifest(path, *, preflight, validate_target, build_command, parse_output,
                          runtime_identity=None):
    """Bind reviewed setup, parameter bounds and native I/O hooks to T-REX.

    Hooks receive an independent setup dict as their final argument. Build receives
    a copy of the context with declared defaults applied. The caller's context is
    unchanged. Preflight and target validation are mandatory operator code.
    """
    path = Path(path).resolve()
    data, ranges, defaults, integers = load_manifest(path)
    digest = _hash(path)
    qualified_contract = data["schema"] == "trex.backend-manifest.v2"
    if data["schema"] == "trex.native-method.v1":
        raise ValueError("Use NativeMethod for completion-marker worker manifests")
    if qualified_contract and not callable(runtime_identity):
        raise ValueError("v2 requires a runtime_identity hook for source/assets/environment pins")
    hooks = (preflight, validate_target, build_command, parse_output)
    if runtime_identity is not None:
        hooks += (runtime_identity,)
    if not all(callable(f) for f in hooks):
        raise ValueError('All four native runtime/input/output hooks are required')
    sources = {str(Path(p).resolve()): _hash(p) for f in hooks
               if (p := inspect.getsourcefile(f)) is not None and Path(p).is_file()}

    def package_sources():
        return {str(p.resolve()): _hash(p) for p in path.parent.rglob("*")
                if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts}

    package_hashes = package_sources() if qualified_contract else {}

    def identity():
        unchanged()
        runtime = runtime_identity(deepcopy(data["setup"]))
        if not isinstance(runtime, dict) or not runtime:
            raise ValueError("runtime_identity must return nonempty verified runtime pins")
        json.dumps(runtime, allow_nan=False)
        host = Path(__file__).parent
        return {"manifest_sha256": digest, "hook_sources_sha256": sources,
                "package_sources_sha256": package_hashes, "runtime": runtime,
                "host_contract_sha256": {name: _hash(host / name) for name in
                    ("backend_manifest.py", "backend_contracts.py", "backend_extensions.py")}}

    def qualification():
        return verify_qualification(receipt_from_environment(data["qualification"]["receipt_env"]),
                                    data["family"], identity(), data["role"])

    def unchanged():
        if (_hash(path) != digest or any(_hash(p) != value for p, value in sources.items())
                or (qualified_contract and package_sources() != package_hashes)):
            raise ValueError('Backend manifest or hook source changed; reload and requalify')

    def check():
        try:
            unchanged()
            result = preflight(deepcopy(data['setup']))
            if result[0] and qualified_contract:
                qualification()
            return result
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return False, str(exc)

    cap = Capability(
        family=data['family'], default_operator_id=data['family'] + '_default',
        default_lane_id=data['family'], default_cost_class=data.get('cost_class'),
        runtime_bucket_id=data['runtime_bucket_id'], availability='available',
        role=data['role'], requires_parent_pdb=data['role'] != 'generator',
        outputs_diagnostic_only=True, allowed_params=ranges,
        integer_params=frozenset(integers), notes=data.get('notes', ''), preflight=check,
    )
    defaults, reasons = _validate_settings(cap, defaults)
    if reasons:
        raise ValueError('Invalid declared defaults: ' + '; '.join(reasons))

    def command(context, *, qualification_smoke=False):
        unchanged()
        proof = "not_established_by_manifest"
        if qualified_contract:
            ok, message = preflight(deepcopy(data["setup"]))
            if not ok:
                raise ValueError("Native preflight failed: " + message)
            proof = ({"status": "qualification_smoke", "identity": identity()}
                     if qualification_smoke else qualification())
        check_target_support(context, data.get("target_support", {}))
        if context.candidate.method_family != cap.family:
            raise ValueError('Candidate family differs from manifest')
        requested = dict(context.candidate.config_delta)
        effective = {**defaults, **requested}
        effective, reasons = _validate_settings(cap, effective)
        if reasons:
            raise ValueError('Invalid method settings or work cap: ' + '; '.join(reasons))
        if adapter.estimate_budget(effective) > adapter.eval_budget_cap:
            raise ValueError('Invalid method settings: declared work cap exceeded')
        if cap.requires_parent_pdb and (context.parent_pdb is None or not context.parent_result_id):
            raise ValueError('Parent-bound method requires a concrete parent')
        bound = replace(context, candidate=replace(context.candidate, config_delta=effective))
        inputs = {str(p): _hash(p) for p in (bound.target_pdb, bound.parent_pdb) if p is not None}
        if validate_target(bound, deepcopy(data['setup'])) is not None:
            raise ValueError('validate_target must return None on success or raise on failure')
        result = validate_backend_command(build_command(bound, deepcopy(data['setup'])), bound.output_root)
        if any(_hash(p) != value for p, value in inputs.items()):
            raise ValueError('Native input translation modified an original target/parent')
        result.output_dir.mkdir(parents=True, exist_ok=True)
        snapshot = result.output_dir / 'trex_method_manifest.json'
        payload = {'manifest_sha256': digest, 'manifest': data, 'hook_sources_sha256': sources,
                   'candidate_id': context.candidate.candidate_id, 'target_id': context.target.target_id,
                   'requested_config': requested, 'effective_config': effective,
                   'input_sha256': inputs, 'qualification': proof}
        with snapshot.open('x') as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
        return result

    def parse(directory, context):
        unchanged()
        snapshot = Path(directory) / 'trex_method_manifest.json'
        launch = json.loads(snapshot.read_text())
        if (launch['manifest_sha256'] != digest or launch['candidate_id'] != context.candidate_id
                or launch['target_id'] != context.target_id):
            raise ValueError('Output belongs to a different manifest/candidate/target')
        rows = validate_extension_records(adapter, parse_output(directory, context, deepcopy(data['setup'])), context)
        for row in rows:
            if row.parent_ids != list(context.parent_ids):
                raise ValueError('Native output lineage differs from parser context')
            json.dumps(row.metrics, allow_nan=False)
        return [replace(row, artifacts={**row.artifacts, 'method_manifest': str(snapshot),
                                       'method_manifest_sha256': _hash(snapshot)}) for row in rows]

    adapter = BackendAdapter(
        capability=cap, build_command=command, parse_output=parse,
        exact_binder_length_range=tuple(data["length_range"]) if data.get("requires_exact_binder_length") else None,
        budget_parameters=tuple(data['work_budget']['parameters']),
        budget_defaults={k: defaults[k] for k in data['work_budget']['parameters']},
        eval_budget_cap=data['work_budget']['cap'],
        hard_ceiling_seconds=data.get('execution', {}).get('hard_ceiling_seconds', 7200),
        incremental_parse_interval_seconds=data.get('execution', {}).get('incremental_parse_interval_seconds'),
        advisory_score_prefix=data['family'] + '_',
        advisory_score_directions=data.get('advisory_scores', {}),
        target_support=data.get('target_support', {}),
        evidence_kind=data.get('evidence_kind', 'native_diagnostic'),
        prepare_qualification=partial(command, qualification_smoke=True) if qualified_contract else None,
        qualification_identity=identity if qualified_contract else None,
    )
    validate_backend_adapter(adapter)
    return adapter
