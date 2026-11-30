"""Command handlers for the user-facing ``trex campaign`` interface."""

from __future__ import annotations

import argparse
import json
import shlex
from contextlib import contextmanager
from pathlib import Path

from .artifacts import write_campaign_artifacts
from .config import CampaignPreflightError, load_campaign
from .environment import applied_environment
from .execution_policy import require_simple_controller
from .preflight import preflight_campaign
from .provenance import check_resume_provenance, write_campaign_provenance
from .run_lock import campaign_run_lock
from .presentation import campaign_json_view, public_controller_argv, render_campaign, render_preflight, render_status
from .status import collect_campaign_status


PREFLIGHT_OUTPUT_SCHEMA = "trex.campaign-preflight"


def add_campaign_parser(subparsers: argparse._SubParsersAction) -> None:
    campaign = subparsers.add_parser(
        "campaign",
        help="inspect, validate and monitor a binder-design campaign",
    )
    commands = campaign.add_subparsers(dest="campaign_command", required=True)

    show = commands.add_parser(
        "show", help="show absolute paths and the effective controller input"
    )
    show.add_argument("config", type=Path)
    show.add_argument("--json", action="store_true", dest="as_json")
    show.add_argument(
        "--controller-command",
        action="store_true",
        help="also print the equivalent trex-controller command",
    )
    show.set_defaults(command_handler=_show)

    preflight = commands.add_parser(
        "preflight", help="validate the resolved input without launching work"
    )
    preflight.add_argument("config", type=Path)
    preflight.add_argument(
        "--strict", action="store_true", help="require all enabled backends"
    )
    preflight.add_argument("--require-model", action="store_true")
    preflight.add_argument("--skip-asset-hash", action="store_true")
    preflight.add_argument("--verify-backend-revisions", action="store_true")
    preflight.add_argument("--verify-checkpoint-content", action="store_true")
    preflight.add_argument("--json", action="store_true", dest="as_json")
    preflight.set_defaults(command_handler=_preflight)

    status = commands.add_parser(
        "status", help="summarize records, execution, evidence, and archive integrity"
    )
    status.add_argument("archive_root", type=Path)
    status.add_argument("--json", action="store_true", dest="as_json")
    status.set_defaults(command_handler=_status)

    # Prospective tau, the PH-P1 scope/control qualification receipt,
    # method receipts and profile.
    from ..campaign_entry import add_receipt_parsers
    from ..proton.ph_p1_qualification import add_parser as add_ph_p1_parser
    from ..proton.tau_operator import add_parsers as add_tau_parsers
    add_tau_parsers(commands)
    add_ph_p1_parser(commands)
    add_receipt_parsers(commands)


def _show(args: argparse.Namespace) -> int:
    campaign = load_campaign(args.config)
    if args.as_json:
        print(json.dumps(campaign_json_view(campaign), indent=2, sort_keys=True))
    else:
        print(render_campaign(campaign))
        if args.controller_command:
            print("\nEquivalent controller command")
            print("  " + shlex.join(["trex-controller", *public_controller_argv(campaign.controller_argv())]))
    return 0


def _preflight(args: argparse.Namespace) -> int:
    campaign = load_campaign(args.config)
    report = preflight_campaign(
        campaign,
        require_backends=args.strict,
        require_model=args.require_model,
        verify_asset_hash=not args.skip_asset_hash,
        verify_backend_revisions=args.verify_backend_revisions,
        verify_checkpoint_content=args.verify_checkpoint_content,
    )
    if args.as_json:
        print(
            json.dumps(
                {
                    "schema": PREFLIGHT_OUTPUT_SCHEMA,
                    "resolved_campaign": campaign.as_dict(),
                    "preflight": report.as_dict(),
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(render_campaign(campaign))
        print("\nPreflight checks")
        print(render_preflight(report))
    return 0 if report.ok else 1


@contextmanager
def _local_server(archive_root: Path):
    """A local server configuration error (invalid llm.server, model not served,
    missing serving Python or model path) is a failed startup preflight (exit 4); an exit
    during startup, the startup deadline and an occupied port keep their crash exits."""
    from ..llm.local_server import LocalServerConfigurationError, managed_local_server
    try:
        with managed_local_server(archive_root):
            yield
    except LocalServerConfigurationError as exc:
        raise CampaignPreflightError(str(exc)) from exc


def _run(args: argparse.Namespace) -> int:
    """Preflight and run a prepared campaign; ``trex design`` (``public_cli._design``) forwards here."""
    try:
        campaign = load_campaign(args.config)
        require_simple_controller(
            campaign.config.execution.evaluation_policy,
            campaign.config.execution.tranche_config_path,
            task_portfolio=campaign.config.policy.mode == "task_portfolio",
        )
        check_resume_provenance(campaign)  # ResumeConfigurationChanged exits 4
        report = preflight_campaign(
            campaign,
            require_backends=not args.dry_run,
            require_model=args.require_model or not args.dry_run,
            verify_backend_revisions=args.verify_backend_revisions,
            verify_checkpoint_content=args.verify_checkpoint_content,
        )
    except (ValueError, FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        # Configuration readers retain their OSError as the explicit cause.
        # Wrapping a transient shared-filesystem error must not turn it into exit4 either.
        cause = exc.__cause__
        if isinstance(cause, OSError) and not isinstance(
            cause, (FileNotFoundError, NotADirectoryError, PermissionError)
        ):
            raise cause from None
        raise CampaignPreflightError(str(exc)) from exc
    # Other storage errors (e.g. EIO/ESTALE/ETIMEDOUT) retain CLI exit2 and the
    # existing bounded restart path rather than becoming permanent input errors.
    print(render_campaign(campaign))
    print("\nPreflight checks")
    print(render_preflight(report))
    if not report.ok:
        # When every failed required check failed for a transient reason (storage
        # hiccup, probe timeout), the same input may pass on retry: exit 1, which the launch
        # restart loop retries, instead of the permanent startup failure 4.
        return 1 if all(check.transient for check in report.failures) else 4
    if args.dry_run:
        print("\nDry run complete; no archive files or workers were created.")
        return 0

    with campaign_run_lock(campaign.config.run.archive_root):
        artifacts = write_campaign_artifacts(campaign)
        print("\nRecorded campaign input")
        print(f"  input     {artifacts.input_path}")
        print(f"  resolved  {artifacts.resolved_path}")

        from ..execution.deadline import allocation_deadline
        env = campaign.environment()
        env["TREX_ALLOCATION_DEADLINE_EPOCH"] = str(allocation_deadline(campaign.config.run.max_wall_hours))
        with applied_environment(env), _local_server(campaign.config.run.archive_root):
            provenance = write_campaign_provenance(campaign, artifacts)
            print("\nRecorded run provenance")
            print(f"  provenance  {provenance.path}")
            print(f"  source SHA  {provenance.source_tree_sha256}")
            print(f"  model SHA   {provenance.model_content_sha256}")

            # Expose paths to extensions through the environment; the built-in
            # controller receives the resolved typed path snapshot.
            # Every local-Qwen LLM call records the verified weights digest;
            # None for remote providers.
            with applied_environment(
                {"TREX_MODEL_DIGEST": provenance.model_content_sha256 or ""}
            ):
                from .. import controller
                from ..identity import ResumeConfigurationChanged

                try:
                    result = controller.main(
                        campaign.controller_argv(),
                        runtime_paths=campaign.runtime_paths(),
                    )
                except (controller.ControllerStartupError, ResumeConfigurationChanged) as exc:
                    # A deterministic start failure is a failed startup preflight
                    # (exit 4); the launch restart loop restarts only crash exits 1/2.
                    raise CampaignPreflightError(str(exc)) from exc
    return int(result or 0)


def _status(args: argparse.Namespace) -> int:
    status = collect_campaign_status(args.archive_root)
    if args.as_json:
        print(json.dumps(status.as_dict(), indent=2, sort_keys=True))
    else:
        print(render_status(status))
    return 0
