"""Applicability of execution acceptance evidence, separate from scientific success.

Scoped configurations bind tests to their frozen controller inputs; unscoped
activations need only a passed receipt. No receipt is upgraded by this module.
"""
from pathlib import Path

from ..identity import digest
from ..campaign_profiles import STRUCTURAL_PROFILES
from ..af2_observation import file_sha256
from .tranches import evaluation_tranche_size

VERSION = "scoped_v1"
TARGET_INPUT_POLICY = "validated_input_v1"
KINDS = ("af2_refold", "tranche_restart", "de_novo_feedback")
FEEDBACK_COMPONENTS = ("generation_feedback", "existing_work_control")
ROLE_FIELDS = ("context_profile", "output_profile", "reference_profile",
               "assessment_profile")
ROLE_DEFAULTS = ("legacy", "legacy", "full_refs", "legacy")
RESTART_FILES = ("trex/execution/tranches.py", "trex/execution/tranche_controller.py",
                 "trex/execution/control_actions.py")


def reuses_target_qualification(config):
    """Prepare-owned policy: reuse software evidence, never measurement identity.

    When absent, activation stays bound to the tested target. This is derived for
    the common structural path, not another authored campaign switch.
    """
    policy = config.get("qualification_target_policy")
    if policy is None:
        return False
    if policy != TARGET_INPUT_POLICY or config.get("observation_profile") not in STRUCTURAL_PROFILES:
        raise ValueError("Invalid target qualification policy for this observation profile")
    return True


def target_qualification_matches(tested, bound, *, reuse=False):
    """An absent/malformed tested identity cannot become reusable evidence."""
    return tested == bound or (reuse and isinstance(tested, str) and len(tested) == 64
                               and all(c in "0123456789abcdef" for c in tested))


def required(config):
    return (config.get("acceptance_scope_version") == VERSION
            or config.get("observation_profile") in STRUCTURAL_PROFILES)


def scope(config, kind):
    if kind not in KINDS:
        raise ValueError("Unknown acceptance kind")
    result = {"target_profile_sha256": digest(config["target_profile"]),
              "evaluator_profile_sha256": digest(config["evaluator_profile"]),
              "observation_profile": config["observation_profile"]}
    from ..evaluation_policy import validate_binding, is_default
    policy = validate_binding(config, config['observation_profile'])
    if not is_default(policy):
        result['evaluation_policy_sha256'] = policy.document()['sha256']
    if kind != "af2_refold":
        result["evaluation_tranche_size"] = evaluation_tranche_size(config)
    if kind == "de_novo_feedback":
        if config.get('automatic_observation') is not None:
            result['automatic_observation'] = config['automatic_observation']
        # A target structure can stay identical while its hotspot constraint changes.
        result["target_constraint_sha256"] = config.get("target_constraint_sha256")
        campaign = config.get("campaign", {})
        result["role_profiles"] = {key: campaign.get(key, default)
                                   for key, default in zip(ROLE_FIELDS, ROLE_DEFAULTS)}
        model = campaign.get("llm_profile_sha256")
        if not isinstance(model, str) or len(model) != 64:
            raise ValueError("Feedback acceptance needs the tested LLM profile identity")
        result["llm_profile_sha256"] = model
    return result


def source_evidence(kind, root):
    if kind == "af2_refold":
        return {}  # predictor/runner/settings/weights are bound by evaluator_profile
    if kind == "tranche_restart":
        return {name: file_sha256(Path(root) / name) for name in RESTART_FILES}
    from .production import source_files
    return source_files(root)  # existing runtime closure, excludes docs/tests


def evidence(config_path, root, kinds):
    """Attach only after the harness has actually passed; never edits old receipts."""
    config_path = Path(config_path)
    return {"acceptance_kinds": list(kinds),
            "tested_controller_config": {"path": str(config_path),
                                         "sha256": file_sha256(config_path)},
            "tested_source_files": {kind: source_evidence(kind, root) for kind in kinds}}


def validate(receipt, config, kind, *, source_root):
    from .production import checked_json
    if receipt.get("status") != "passed":
        raise ValueError("Incomplete core acceptance: " + kind)
    if kind == "de_novo_feedback" and "components" in receipt:
        if set(receipt["components"]) != set(FEEDBACK_COMPONENTS):
            raise ValueError("Feedback acceptance requires both mandatory components")
        for name in FEEDBACK_COMPONENTS:
            component = checked_json(receipt["components"][name])
            if component.get("acceptance_component") != name:
                raise ValueError("Feedback component identity differs: " + name)
            _validate_scoped(component, config, kind, source_root=source_root)
        return
    if kind == "de_novo_feedback" and receipt.get("acceptance_component"):
        raise ValueError("A single feedback component cannot qualify full acceptance")
    _validate_scoped(receipt, config, kind, source_root=source_root)


def _validate_scoped(receipt, config, kind, *, source_root):
    from .production import checked_json
    if receipt.get("status") != "passed":
        raise ValueError("Incomplete core acceptance: " + kind)
    if not required(config):
        return
    if kind not in receipt.get("acceptance_kinds", []):
        raise ValueError("Acceptance does not demonstrate " + kind)
    try:
        tested = checked_json(receipt["tested_controller_config"])
        tested_scope, requested_scope = scope(tested, kind), scope(config, kind)
        if reuses_target_qualification(config):
            # Keep original receipts and their full tested scope intact. The
            # role, evaluator, tranche and automatic-observation contracts still
            # match exactly. The new run binds its own input independently.
            for key in ("target_profile_sha256", "target_constraint_sha256"):
                tested_scope.pop(key, None)
                requested_scope.pop(key, None)
        if kind == "de_novo_feedback":
            # Shared execution acceptance is not a model-quality certificate.
            # Keep the actual tested model in the original receipt; prepare
            # separately checks the requested model's real provider receipt.
            tested_scope.pop("llm_profile_sha256")
            requested_scope.pop("llm_profile_sha256")
        if tested_scope != requested_scope:
            raise ValueError("Acceptance tested scope differs: " + kind)
        tested_source = receipt.get("tested_source_files", {}).get(kind)
        requested_source = source_evidence(kind, source_root)
        if kind == "de_novo_feedback":
            if not isinstance(tested_source, dict):
                raise ValueError("Acceptance lacks tested runtime: " + kind)
            # This module decides evidence applicability, not worker/LLM
            # execution. Its policy-only changes need CPU contract tests, not
            # a repeated native GPU cycle. Activation still binds this file.
            policy_file = "trex/execution/acceptance_scope.py"
            tested_source = {k: v for k, v in tested_source.items() if k != policy_file}
            requested_source = {k: v for k, v in requested_source.items() if k != policy_file}
        if tested_source != requested_source:
            raise ValueError("Acceptance tested runtime differs: " + kind)
    except (KeyError, TypeError) as exc:
        raise ValueError("Acceptance lacks frozen tested configuration: " + kind) from exc
