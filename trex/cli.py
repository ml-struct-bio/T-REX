"""Top-level T-REX command-line interface."""

from __future__ import annotations

import argparse
import sys

from .campaign.cli import add_campaign_parser
from .campaign.config import ConfigError, CampaignPreflightError
from .public_cli import add_public_parsers
from .tasks.cli import add_task_parser


def _report(args):
    from .reporting.cli import report_command

    return report_command(args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trex",
        description="Configure, run, and inspect T-REX binder-design campaigns.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_public_parsers(subparsers)
    add_campaign_parser(subparsers)
    add_task_parser(subparsers)
    report = subparsers.add_parser("report", help="Create a read-only campaign HTML report")
    report.add_argument("run_dir", help="Run directory containing archive/, or archive itself")
    report.add_argument("output_dir", nargs="?", help="New report directory; defaults to run/reports/<capture-id> outside the archive")
    report.add_argument("--tick", help="Inspect an exact recorded decision tick")
    report.add_argument("--ticks", type=int, default=5, help="Number of recent decision ticks to show (default 5)")
    report.set_defaults(command_handler=_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.command_handler(args))
    except CampaignPreflightError as exc:
        print(f"trex: startup preflight failed: {exc}", file=sys.stderr)
        return 4
    except (ConfigError, OSError, ValueError) as exc:
        print(f"trex: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
