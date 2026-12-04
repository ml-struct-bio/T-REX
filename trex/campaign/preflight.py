"""Preflight the resolved campaign contract without starting workers."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..cross_campaign_memory import cross_campaign_memory_metadata
from ..validation import Check, transient_failure, validate_install
from .environment import applied_environment
from .models import ResolvedCampaign


PREFLIGHT_REPORT_SCHEMA = "trex.preflight-report"


@dataclass(frozen=True)
class PreflightReport:
    """Structured checks suitable for both terminal and JSON output."""

    checks: tuple[Check, ...]

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(
            check for check in self.checks if check.required and check.status == "fail"
        )

    @property
    def ok(self) -> bool:
        return not self.failures

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": PREFLIGHT_REPORT_SCHEMA,
            "ok": self.ok,
            "failure_count": len(self.failures),
            "checks": [asdict(check) for check in self.checks],
        }


def _nearest_existing_parent(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _llm_check(campaign: ResolvedCampaign) -> Check:
    llm = campaign.config.llm
    return Check(
        "LLM provider",
        "ok" if llm.model.startswith(("claude-cli/claude-", "vllm/Qwen/")) else "fail",
        llm.model,
    )


def _input_checks(campaign: ResolvedCampaign, *, allow_draft_activation=False) -> list[Check]:
    archive = campaign.config.run.archive_root
    parent = _nearest_existing_parent(archive)
    executed_source_root = Path(__file__).resolve().parents[2]
    configured_source_root = campaign.runtime_paths().repo_root.resolve()
    writable = parent.is_dir() and os.access(parent, os.W_OK)
    archive_detail = (
        f"{archive} (existing archive; controller will resume)"
        if archive.is_dir()
        else f"{archive} (will be created; nearest parent: {parent})"
    )
    checks = [
        Check(
            "campaign source SHA256",
            "ok",
            campaign.source_sha256,
        ),
        Check(
            "executed T-REX source",
            "ok" if configured_source_root == executed_source_root else "fail",
            (
                str(executed_source_root)
                if configured_source_root == executed_source_root
                else (
                    f"running={executed_source_root} "
                    f"configured={configured_source_root}"
                )
            ),
        ),
        Check(
            "archive output",
            "ok" if writable else "fail",
            archive_detail,
        ),
        Check(
            "worker GPU mapping",
            "ok",
            ",".join(campaign.config.run.worker_gpus),
        ),
        _llm_check(campaign),
    ]
    if campaign.config.execution.evaluation_policy == "sequence_evaluation_batches":
        checks.append(_tranche_config_check(campaign.config.execution.tranche_config_path,
                                           campaign.config.execution.evaluation_tranche_size,
                                           campaign.config.execution.automatic_observation,
                                           campaign.config.execution.strict_thresholds,
                                           evaluation_tail_policy=campaign.config.execution.evaluation_tail_policy,
                                           allow_draft_activation=allow_draft_activation))
    memory_path = campaign.config.memory.cross_campaign_path
    if memory_path is None:
        checks.append(Check("cross-campaign memory", "ok", "disabled", required=False))
    else:
        try:
            metadata = cross_campaign_memory_metadata(memory_path)
        except (OSError, ValueError, TypeError) as exc:
            checks.append(
                Check(
                    "cross-campaign memory",
                    "fail",
                    f"{type(exc).__name__}: {exc}",
                    transient=transient_failure(exc),
                )
            )
        else:
            checks.append(
                Check(
                    "cross-campaign memory",
                    "ok",
                    f"{memory_path} sha256={metadata['sha256']}",
                )
            )
    return checks


def _tranche_config_check(path_text: str, tranche_size=None, automatic_observation=None, strict_thresholds=None,
                         *, evaluation_tail_policy=None, allow_draft_activation=False) -> Check:
    """A sequence-tranche run needs a frozen controller config (never a template).

    Checked-in campaign configurations name a ``trex.campaign-template.v1``
    file; only ``trex prepare`` turns it into a run. A certified production config
    additionally needs its content-pinned reviewed activation (``trex approve``); an
    uncertified one carries a ``prepared_unverified`` activation. The controller
    re-validates the whole activation at start.
    """
    import json
    name = "sequence-tranche controller config"
    hint = ("checked-in campaign templates become runs only through `trex prepare` "
            "and `trex approve`")
    path = Path(path_text)
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return Check(name, "fail", f"{path}: {type(exc).__name__}: {exc}; {hint}",
                     transient=transient_failure(exc))
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema != "trex.tranche-controller":
        return Check(name, "fail", f"{path} is {schema!r}, not a frozen trex.tranche-controller config; {hint}")
    if value.get('automatic_observation') != automatic_observation:
        return Check(name, 'fail', 'campaign YAML and frozen controller automatic_observation differ')
    if 'resolved_evaluation_policy' in value:
        from ..evaluation_policy import validate_binding, resolve
        try:
            actual_policy = validate_binding(value, value.get('observation_profile'))
            if actual_policy != resolve(value.get('observation_profile'), strict_thresholds):
                raise ValueError('campaign YAML and frozen controller strict_thresholds differ')
        except (TypeError, ValueError) as exc:
            return Check(name, 'fail', str(exc))
    elif strict_thresholds is not None:
        return Check(name, 'fail', 'strict_thresholds requires an explicit frozen evaluation policy')
    if evaluation_tail_policy is not None and value.get("evaluation_tail_policy", "automatic") != evaluation_tail_policy:
        return Check(name, "fail", "campaign YAML and frozen controller evaluation_tail_policy differ")
    if tranche_size is not None:
        from ..execution.tranches import evaluation_tranche_size
        try:
            if evaluation_tranche_size(value) != tranche_size:
                raise ValueError("campaign YAML and frozen controller evaluation_tranche_size differ")
        except (TypeError, ValueError) as exc:
            return Check(name, "fail", str(exc))
    if value.get("mode") == "campaign_production":
        from ..execution.production import REVIEWED_STATUS, checked_json
        try:
            activation = checked_json(value["production_activation"])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            return Check(name, "fail", f"production activation unavailable: {type(exc).__name__}: {exc}",
                         transient=transient_failure(exc))
        from ..qualification.policy import required
        allowed_statuses = ({REVIEWED_STATUS, "draft"} if allow_draft_activation else {REVIEWED_STATUS})
        if not required(value):
            allowed_statuses = {"prepared_unverified"}
        if activation.get("status") not in allowed_statuses:
            return Check(name, "fail", f"production activation status is {activation.get('status')!r}; "
                                       "run `trex approve` with an explicit reviewer")
    return Check(name, "ok", f"{path} mode={value.get('mode')}")


def preflight_campaign(
    campaign: ResolvedCampaign,
    *,
    require_backends: bool = False,
    require_model: bool = False,
    verify_asset_hash: bool = True,
    verify_backend_revisions: bool = True,
    verify_checkpoint_content: bool = False,
    allow_draft_activation: bool = False,
) -> PreflightReport:
    """Validate user input, target assets, adapters, backend revisions and optional checkpoints."""

    with applied_environment(campaign.environment()):
        installation = validate_install(
            target=campaign.target.name,
            enabled_families=campaign.effective_families,
            target_config=campaign.target.config_path,
            target_pdb=campaign.target.pdb_path,
            asset_root=campaign.config.target.asset_root,
            require_backends=require_backends,
            require_model=require_model,
            verify_asset_hash=verify_asset_hash,
            verify_backend_revisions=verify_backend_revisions,
            verify_checkpoint_content=verify_checkpoint_content,
        )
    return PreflightReport(tuple(_input_checks(campaign, allow_draft_activation=allow_draft_activation) + installation))
