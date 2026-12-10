"""Concise public commands layered over the reviewed campaign interfaces."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from .campaign import cli as campaign_cli
from .campaign.config import ConfigError
from .campaign.environment import applied_environment
from .campaign.status import collect_campaign_status
from .campaign_entry import add_parsers as add_campaign_entry_parsers
from .export_best_n import default_out_dir, main as export_main
from .setup_installation import setup_installation


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_profile(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile",
        type=Path,
        help="installation profile to source before the run (launch.sbatch passes the run's runtime.env); "
        "none by default",
    )


def add_public_parsers(subparsers: argparse._SubParsersAction) -> None:
    setup = subparsers.add_parser(
        "setup",
        help="install pinned backends, environments, tools, checkpoints and profiles",
    )
    setup.add_argument(
        "--asset-root",
        type=Path,
        default=Path("../T-REX-assets"),
        help="checkpoint/target directory (default: ../T-REX-assets)",
    )
    setup.add_argument(
        "--asset-zip",
        type=Path,
        help="import the assets from a mirror ZIP (scripts/manage_assets.py build-zip) "
        "instead of downloading them from their upstream sources",
    )
    setup.add_argument(
        "--with-qwen",
        action="store_true",
        help="also install the Qwen3.6-27B-FP8 snapshot (about 31 GB; only for the local Qwen profiles)",
    )
    setup.add_argument(
        "--with-qwen4",
        action="store_true",
        help="also install the Qwen4-35B-A3B-FP8 snapshot (about 60 GB) and its serving "
        "environment .venv-serving-qwen4 (only for the qwen4_32k_nothink profile)",
    )
    setup.add_argument(
        "--cuda-home",
        type=Path,
        help="CUDA 12 toolkit with bin/nvcc for PXDesign (default: $CUDA_HOME or nvcc on PATH)",
    )
    setup.add_argument(
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 1, 16),
        help="parallel compile jobs for Foldseek/MMseqs2 (default: up to 16)",
    )
    setup.set_defaults(command_handler=_setup)

    design = subparsers.add_parser(
        "design",
        help="run a prepared campaign (a `trex prepare` run's campaign.yaml) inside the current GPU allocation",
    )
    design.add_argument("config", type=Path)
    _add_profile(design)
    design.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve and preflight without writing an archive or starting workers",
    )
    design.add_argument("--verify-checkpoint-content", action="store_true")
    design.set_defaults(command_handler=_design)

    status = subparsers.add_parser(
        "status", help="summarize progress and archive integrity"
    )
    status.add_argument("archive_root", type=Path)
    status.add_argument("--json", action="store_true", dest="as_json")
    status.set_defaults(command_handler=campaign_cli._status)

    export = subparsers.add_parser(
        "export", help="write a ranked manifest and copy selected structures"
    )
    export.add_argument("archive_root", type=Path)
    export.add_argument("--target-id")
    export.add_argument("--n", type=int, default=100)
    export.add_argument("--out-dir", type=Path, help="default: <archive>_best<N>_export beside the archive")
    export.add_argument("--no-copy", action="store_true")
    export.add_argument("--no-dedup", action="store_true")
    export.add_argument("--foldseek-binary", default="foldseek")
    export.add_argument("--mmseqs-binary", default="mmseqs")
    export.add_argument("--allow-missing-structure", action="store_true")
    export.add_argument("--overwrite", action="store_true")
    export.set_defaults(command_handler=_export)

    # Prepared-run lifecycle: prepare, approve, verify-run, readout.
    # Export, tau, PH-P1, method-receipt and profile are under `trex campaign`.
    add_campaign_entry_parsers(subparsers)


def _setup(args: argparse.Namespace) -> int:
    setup_installation(
        root=_repository_root(),
        asset_root=args.asset_root,
        asset_zip=args.asset_zip,
        jobs=args.jobs,
        with_qwen=args.with_qwen,
        with_qwen4=args.with_qwen4,
        cuda_home=args.cuda_home,
    )
    return 0


def _profile_environment(profile: Path | None) -> dict[str, str]:
    if profile is None:
        return {}
    selected = profile.expanduser().resolve()
    if not selected.is_file():
        raise ConfigError(f"installation profile not found: {selected}")
    script = 'set -a\nsource "$1"\nset +a\nexec env -0'
    result = subprocess.run(
        ["bash", "-c", script, "trex-profile", str(selected)],
        env=os.environ.copy(),
        capture_output=True,
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        raise ConfigError(f"could not load installation profile {selected}: {detail}")
    environment: dict[str, str] = {}
    for item in result.stdout.split(b"\0"):
        if not item or b"=" not in item:
            continue
        name, value = item.split(b"=", 1)
        environment[os.fsdecode(name)] = os.fsdecode(value)
    return environment


TEMPLATE_REDIRECT = (
    "{path} needs to be prepared before it can run. "
    "T-REX runs a campaign through `trex prepare --config <campaign.yaml>`, which writes a run "
    "directory; submit it with `sbatch <run>/launch.sbatch`."
)


def _template_without_prepared_execution(path: Path) -> bool:
    """Recognize authoring inputs while leaving controller config validation to design."""
    from .campaign.config import parse_campaign
    from .campaign.structural_definition import SCHEMA as STRUCTURAL_TEMPLATE_SCHEMA
    from .campaign_entry import TEMPLATE_SCHEMA
    from .document_formats import document_schema

    try:
        campaign = parse_campaign(path)
    except ConfigError as exc:
        # An unfinished scaffold has this specific validation error. Let design
        # report every other input error through its normal preflight path.
        return str(exc) == "Sequence tranches require an explicit frozen config path"

    reference = campaign.execution.tranche_config_path
    if reference is None:
        return False
    try:
        config = json.loads(Path(reference).read_bytes())
        return isinstance(config, dict) and document_schema(config) in (STRUCTURAL_TEMPLATE_SCHEMA, TEMPLATE_SCHEMA)
    except (OSError, ValueError):
        return False  # Let the existing loader report the underlying path or format error.


def _design(args: argparse.Namespace) -> int:
    if _template_without_prepared_execution(args.config):
        raise ConfigError(TEMPLATE_REDIRECT.format(path=args.config))
    profile = _profile_environment(args.profile)
    forwarded = argparse.Namespace(
        config=args.config,
        dry_run=args.dry_run,
        require_model=not args.dry_run,
        verify_checkpoint_content=args.verify_checkpoint_content,
    )
    with applied_environment(profile):
        return campaign_cli._run(forwarded)


def _export(args: argparse.Namespace) -> int:
    from .reporting.cli import archive_from_run
    # A run directory exports its archive/, like `trex status` and `trex report`.
    archive = archive_from_run(args.archive_root, required=False)
    target_id = args.target_id
    if not target_id:
        status = collect_campaign_status(archive)
        if status.campaign_input:
            target_id = status.campaign_input.get("target_id")
        if not target_id and status.latest_evidence:
            target_id = status.latest_evidence.get("target_id")
    if not target_id:
        raise ConfigError(
            "could not infer target ID from the archive; provide --target-id"
        )
    # The default output lies beside the archive, never inside it.
    out_dir = (args.out_dir or default_out_dir(archive, args.n)).expanduser().resolve()
    forwarded = [
        "--archive-root",
        str(archive),
        "--target-id",
        str(target_id),
        "--n",
        str(args.n),
        "--out-dir",
        str(out_dir),
        "--foldseek-binary",
        args.foldseek_binary,
        "--mmseqs-binary",
        args.mmseqs_binary,
    ]
    for enabled, flag in (
        (args.no_copy, "--no-copy"),
        (args.no_dedup, "--no-dedup"),
        (args.allow_missing_structure, "--allow-missing-structure"),
        (args.overwrite, "--overwrite"),
    ):
        if enabled:
            forwarded.append(flag)
    return int(export_main(forwarded))
