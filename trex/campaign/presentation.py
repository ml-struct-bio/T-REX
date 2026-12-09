"""Human-readable rendering for campaign inputs and outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .models import ResolvedCampaign
from .preflight import PreflightReport
from .status import CampaignStatus


def _section(title: str, rows: Iterable[tuple[str, Any]]) -> list[str]:
    materialized = [(key, value) for key, value in rows]
    width = max((len(key) for key, _ in materialized), default=0)
    lines = [title]
    lines.extend(f"  {key:<{width}}  {value}" for key, value in materialized)
    return lines


def _llm_rows(config) -> tuple[tuple[str, Any], ...]:
    llm = config.llm
    return (
        ("LLM provider", "local Qwen / vLLM" if llm.model.startswith("vllm/") else "Claude Code CLI / subscription"),
        ("transport", llm.base_url or llm.binary),
        ("call timeout", f"{llm.timeout_s:g} s"),
        ("output token limit", llm.max_tokens),
    )




def public_controller_argv(argv):
    """Copy the current controller command for display."""
    return list(argv)

def campaign_json_view(campaign: ResolvedCampaign) -> dict:
    """Copy current campaign inputs and exact runtime audit fields for display."""
    from copy import deepcopy
    return deepcopy(campaign.as_dict())

def render_campaign(campaign: ResolvedCampaign) -> str:
    config = campaign.config
    runtime_paths = campaign.runtime_paths()
    sections = [
        _section(
            "Campaign",
            (
                ("name", config.name),
                ("source", campaign.source_path),
                ("source SHA256", campaign.source_sha256),
            ),
        ),
        _section(
            "Target input",
            (
                ("name", campaign.target.name),
                ("target ID", campaign.target.target_id),
                ("constraint", campaign.target.config_path),
                ("PDB", campaign.target.pdb_path),
            ),
        ),
        _section(
            "Execution",
            (
                ("archive", config.run.archive_root),
                ("controller time limit", f"{config.run.max_wall_hours:g} h (cumulative)"),
                ("seed", config.run.seed),
                ("worker GPUs", ", ".join(config.run.worker_gpus)),
                ("families", ", ".join(campaign.effective_families)),
            ),
        ),
        _section(
            "Decision policy",
            (
                *_llm_rows(config),
                ("LLM model", config.llm.model),
                ("critic", "on" if config.policy.critic else "off"),
                ("evidence skip", "on" if config.policy.evidence_skip else "off"),
                ("exemplars", "on" if config.policy.exemplars else "off"),
                ("Foldseek SU TM", config.policy.foldseek_su_tm_score),
                ("collapse TM", config.policy.foldseek_collapse_tm_score),
                (
                    "cross-campaign memory",
                    config.memory.cross_campaign_path or "disabled",
                ),
            ),
        ),
        _section(
            "Backend runtime",
            (
                ("T-REX repository", runtime_paths.repo_root),
                ("external root", runtime_paths.external_root),
                ("Complexa repository", runtime_paths.complexa_repo),
                ("Complexa Python", runtime_paths.complexa_python),
                ("legacy Complexa repository", runtime_paths.legacy_complexa_repo),
                ("AF2 parameters", runtime_paths.af2_data_dir),
                ("ProteinMPNN weights", runtime_paths.proteinmpnn_weights),
                ("Foldseek binary", runtime_paths.foldseek_command),
                ("MMseqs binary", runtime_paths.mmseqs_command),
            ),
        ),
    ]
    if campaign.resolution_notes:
        sections.append(
            _section(
                "Resolution notes",
                (
                    (str(index), note)
                    for index, note in enumerate(campaign.resolution_notes, 1)
                ),
            )
        )
    return "\n\n".join("\n".join(section) for section in sections)


def render_preflight(report: PreflightReport) -> str:
    width = max((len(check.name) for check in report.checks), default=0)
    lines = [
        f"{check.status.upper():4}  {check.name:<{width}}  {check.detail}"
        for check in report.checks
    ]
    lines.append(
        "\nPreflight passed."
        if report.ok
        else f"\nPreflight failed: {len(report.failures)} required check(s)."
    )
    return "\n".join(lines)


def _number(value, digits=2) -> str:
    return "-" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _method_lines(methods: dict) -> list[str]:
    w = max(len("Method"), *(len(name) for name in methods)) + 2
    header = f"{'':<{w}}{'own runs':<28}{'ProteinMPNN redesign':<28}{'SolubleMPNN redesign':<28}total"
    columns = f"{'Method':<{w}}" + f"{'launches':>9}{'GPU-h':>7}{'strict':>7}{'SU':>5}" * 3 + f"{'SU':>6}{'SU/GPU-h':>10}"
    lines = [header, columns]
    for name, parts in methods.items():
        cells = "".join(f"{parts[p]['launches']:>9}{parts[p]['gpu_h']:>7.1f}{parts[p]['strict']:>7}{parts[p]['su']:>5}"
                        for p in ("own", "proteinmpnn_redesign", "solublempnn_redesign"))
        total = parts["total"]
        rate = total["su"] / total["gpu_h"] if total["gpu_h"] > 0 else None
        lines.append(f"{name:<{w}}{cells}{total['su']:>6}{_number(rate, 1):>10}")
    lines.append("GPU-h here: job GPU-h of each method (generation + AF2 scoring); the Success line divides by allocated GPU-h.")
    return lines


def _age(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min" if seconds < 7200 else f"{seconds / 3600:.1f} h"


def render_status(status: CampaignStatus) -> str:
    """Short progress view; `--json` and `trex report` keep the full detail."""
    root = Path(status.archive_root)
    evidence = status.latest_evidence or {}
    clock = status.runtime_checkpoint or evidence
    identity = status.campaign_input or {}
    target = status.target or {}
    run = [("Run", root.parent.name if root.name == "archive" else root.name)]
    if status.runtime_checkpoint:
        run[0] = ("Run", f"{run[0][1]}   (updated {_age(status.runtime_checkpoint['age_seconds'])} ago)")
    target_text = " · ".join(str(part) for part in (
        identity.get("target_id") or evidence.get("target_id"),
        target.get("chains") and "chains " + ",".join(target["chains"]),
        target.get("hotspots") and "hotspots " + ",".join(target["hotspots"])) if part)
    rows = [*run, ("Archive", root), ("Target", target_text or "not recorded")]
    if clock:
        limit = identity.get("max_wall_hours")
        rows.append(("Time", f"{_number(clock.get('elapsed_wall_h'))} h elapsed · "
                             f"{_number(clock.get('remaining_wall_h'))} h left"
                             + (f" (of {limit:g} h)" if isinstance(limit, (int, float)) else "")))
    if evidence:
        rows.append(("GPU-h", f"{_number(evidence.get('allocated_worker_gpu_h_total'))} allocated · "
                              f"{_number(evidence.get('recorded_gpu_h_total'))} used by finished jobs · "
                              f"{_number(evidence.get('worker_wall_gpu_count'), 0)} worker GPU(s)"))
        rows.append(("Success", f"strict {evidence.get('strict_count', 0)} · SU {evidence.get('run_su_count', 0)} · "
                                f"SU/GPU-h {_number(evidence.get('run_su_per_allocated_worker_gpu_h_total'))}"))
    else:
        rows.append(("Evidence", "none yet"))
    calls = status.llm_calls or {}
    if calls.get("total"):
        rows.append(("LLM", f"{calls['total']} calls · {calls['failed']} failed"))
    width = max(len(key) for key, _ in rows)
    lines = [f"{key:<{width}}  {value}" for key, value in rows]
    if status.methods:
        lines += ["", *_method_lines(status.methods)]
    problems = []
    if calls.get("latest_failed"):
        problems.append(f"latest LLM call failed: {calls['last_failure']} (docs/claude-cli.md)")
    if status.skipped_records:
        problems.append(f"skipped archive records: {status.skipped_records}")
    problems += list(status.warnings)
    lines += [""] * bool(problems) + [f"!  {problem}" for problem in problems]
    return "\n".join(lines)
