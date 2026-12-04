"""Low-level ``trex-controller`` argument adapter.

The recommended YAML interface translates to these arguments. Keeping this
parser separate makes the production controller consume resolved input instead
of also owning user-interface definitions.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path


def _env(name: str, kind, *, empty_is_none: bool = False):
    raw = os.environ.get(name)
    if raw is None or (empty_is_none and raw == ""):
        return None
    try:
        return kind(raw)
    except ValueError:
        raise SystemExit(f"Invalid {name}={raw!r}") from None


def controller_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T-REX asynchronous closed-loop controller"
    )
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument(
        "--target-constraint",
        type=Path,
        required=True,
        help="JSON file containing one TargetConstraint",
    )
    parser.add_argument("--target-pdb", required=True)
    parser.add_argument(
        "--vllm-base-url",
        default=os.environ.get("TREX_VLLM_BASE_URL", ""),
        help="OpenAI-compatible URL used by Planner and Supervisor (Qwen/vLLM)",
    )
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("TREX_LLM_MODEL") or None,
        help=("model identifier used by Planner and Supervisor; campaign profiles "
              "require it or --llm-profile"),
    )
    parser.add_argument(
        "--llm-profile",
        default=os.environ.get("TREX_LLM_PROFILE") or None,
        help="named LLM profile (qwen_32k_nothink, qwen_32k, sonnet55_32k_medium, opus5_32k_medium; historical presets remain available)",
    )
    # Unset values resolve from the named profile or the provider defaults.
    parser.add_argument("--llm-timeout-s", type=float, default=_env("TREX_LLM_TIMEOUT_S", float))
    parser.add_argument("--llm-max-tokens", type=int, default=_env("TREX_LLM_MAX_TOKENS", int))
    parser.add_argument("--llm-max-retries", type=int, default=_env("TREX_LLM_MAX_RETRIES", int))
    parser.add_argument("--llm-thinking", type=int, choices=(0, 1), default=_env("TREX_LLM_THINKING", int))
    parser.add_argument("--llm-effort", default=_env("TREX_LLM_EFFORT", str, empty_is_none=True))
    parser.add_argument("--llm-capture-thinking", type=int, choices=(0, 1),
                        default=_env("TREX_LLM_CAPTURE_THINKING", int))
    parser.add_argument(
        "--max-wall-h", type=float, default=48.0,
        help=(
            "total controller hours, including resumed elapsed time (default: 48); "
            "also the scheduler allocation"
        ),
    )
    parser.add_argument(
        "--worker-gpus",
        default=os.environ.get("TREX_WORKER_GPUS") or None,
        help=("comma-separated unique GPU identifiers for scientific workers "
              "(campaign runs must declare them)"),
    )
    parser.add_argument(
        "--enabled-families",
        default="",
        help=(
            "comma-separated family whitelist; empty enables every registered "
            "family"
        ),
    )
    parser.add_argument(
        "--enable-critic", type=int, choices=(0, 1), default=None,
        help="must be 0: campaigns have no Critic role (accepted for compatibility)",
    )
    parser.add_argument(
        "--enable-evidence-skip", type=int, choices=(0, 1), default=0,
        help="accepted for compatibility; no effect (decisions are never reused)",
    )
    parser.add_argument(
        "--enable-exemplars", type=int, choices=(0, 1), default=1,
        help="1 includes best and near-miss exemplars in Planner evidence",
    )
    parser.add_argument(
        "--foldseek-su-tm-score",
        type=float,
        default=0.60,
        help="binder-chain Foldseek threshold for the live SU objective",
    )
    parser.add_argument(
        "--foldseek-collapse-tm-score",
        type=float,
        default=0.60,
        help="Foldseek threshold for collapse and near-miss diagnostics",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="campaign seed mixed into every seedable backend launch",
    )
    parser.add_argument(
        "--selector-mode-window-k",
        type=int,
        default=10,
        help="length of execution_realization.recent_started in the evidence record",
    )
    return parser


def parse_controller_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the execution boundary consumed by the controller."""

    args = controller_parser().parse_args(argv)
    for name, value in (
        ("--foldseek-su-tm-score", args.foldseek_su_tm_score),
        ("--foldseek-collapse-tm-score", args.foldseek_collapse_tm_score),
    ):
        if not 0.0 < value <= 1.0:
            raise SystemExit(f"{name} must be in (0, 1], got {value}")
    if not math.isfinite(args.max_wall_h) or args.max_wall_h <= 0:
        raise SystemExit(
            f"--max-wall-h must be finite and greater than zero, got {args.max_wall_h}"
        )
    _resolve_profile_settings(args)
    if args.seed < 0:
        raise SystemExit(f"--seed must be >=0, got {args.seed}")
    if args.selector_mode_window_k < 1:
        raise SystemExit(
            "--selector-mode-window-k must be >=1, "
            f"got {args.selector_mode_window_k}"
        )
    return args


def _resolve_profile_settings(args: argparse.Namespace) -> None:
    """Validate the goal profile and apply the explicit LLM profile contract."""
    import json
    from ..campaign_profiles import goal_profile
    from ..llm.profiles import resolve_llm
    from ..llm.claude_cli_client import EFFORT_LEVELS, thinking_is_mandatory
    try:
        goal_profile()  # validates TREX_CAMPAIGN_GOAL_PROFILE (rejects unsupported profiles)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.enable_critic is None:
        args.enable_critic = 0
    if args.enable_critic:
        raise SystemExit("The campaign Critic is not supported; --enable-critic must be 0")
    if args.worker_gpus is None:
        raise SystemExit("Campaign runs require explicit --worker-gpus/TREX_WORKER_GPUS")
    explicit = {}
    for key, value in (("timeout_s", args.llm_timeout_s), ("max_tokens", args.llm_max_tokens),
                       ("max_retries", args.llm_max_retries), ("capture_thinking", args.llm_capture_thinking),
                       ("enable_thinking", args.llm_thinking)):
        if value is not None:
            explicit[key] = bool(value) if key in {"enable_thinking", "capture_thinking"} else value
    if args.llm_effort is not None:
        explicit["effort"] = args.llm_effort
    try:
        resolved = resolve_llm(model=args.llm_model, profile=args.llm_profile,
                               explicit=explicit, campaign=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    provider = resolved.provider
    args.llm_model = resolved.model
    args.llm_timeout_s = resolved.timeout_s
    args.llm_max_tokens = resolved.max_tokens
    args.llm_max_retries = resolved.max_retries
    args.llm_thinking = int(resolved.enable_thinking)
    args.llm_capture_thinking = int(resolved.capture_thinking)
    args.llm_effort = resolved.effort
    args.llm_planner_temperature = resolved.planner_temperature
    args.llm_supervisor_temperature = resolved.supervisor_temperature
    args.llm_provider = provider
    if provider == "vllm":
        # Qualified local-Qwen transport: loopback endpoint only.
        from ..llm.registry import validate_local_qwen_endpoint
        try:
            validate_local_qwen_endpoint(args.vllm_base_url)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if explicit.get("effort"):
            raise SystemExit("Qwen uses thinking flags; --llm-effort is not supported")
        args.llm_effort = None
    elif args.vllm_base_url:
        if provider == "claude_cli":
            raise SystemExit("API endpoints are disabled for Claude Code CLI")
        args.vllm_base_url = ""  # SDK providers use their own endpoints.
    if (not math.isfinite(args.llm_timeout_s) or args.llm_timeout_s <= 0 or args.llm_max_tokens < 1
            or not 0 <= args.llm_max_retries <= 3):
        raise SystemExit("Invalid LLM timeout, token limit or retry count")
    if args.llm_effort is not None and args.llm_effort not in EFFORT_LEVELS:
        raise SystemExit(f"--llm-effort must be one of {EFFORT_LEVELS}")
    if (args.llm_effort or args.llm_capture_thinking) and not (
            args.llm_thinking or thinking_is_mandatory(args.llm_model)):
        raise SystemExit("LLM effort/capture require thinking")
    # Per-call records name the run profile and its decoding.
    os.environ["TREX_LLM_RESOLVED"] = json.dumps(resolved.as_record(), sort_keys=True)
