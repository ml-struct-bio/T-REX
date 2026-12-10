"""Operator-only CLI adapter. No campaign creation, approval or submission."""
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from .view import FILES, write_view


def archive_from_run(path, *, required=True):
    """The archive of a run directory or of the archive itself (``trex report`` and ``trex status``).

    ``required=False`` returns the given directory when it holds no recognized
    archive file (an empty or partial archive), instead of raising.
    """
    root = Path(path).expanduser().resolve()
    direct = any((root/name).is_file() for name in FILES)
    child = root/'archive'
    nested = child.is_dir() and any((child/name).is_file() for name in FILES)
    if direct and nested:
        raise ValueError('Ambiguous run/archive directory; pass the exact archive path')
    if direct:
        return root
    if nested:
        return child
    if not required:
        return root
    raise ValueError('No supported archive found; pass the run directory or its archive directory')


def default_report_directory(run_or_archive, archive):
    """Choose a fresh report beneath the run, keeping direct archives untouched."""
    supplied = Path(run_or_archive).expanduser().resolve()
    archive = Path(archive).resolve()
    if supplied != archive or archive.name == "archive":
        parent = archive.parent / "reports"
    else:
        parent = archive.parent / f"{archive.name}-reports"
    capture = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    return parent / capture


def report_command(args):
    archive = archive_from_run(args.run_dir)
    output = (Path(args.output_dir).expanduser().resolve() if args.output_dir
              else default_report_directory(args.run_dir, archive))
    view = write_view(archive, output, tick=args.tick, ticks=args.ticks)
    print(f'HTML: {output / "index.html"}')
    print(f'JSON: {output / "report.json"}')
    print(f'Captured: {view["captured_at"]}; latest recorded evidence tick: {view["summary"]["latest_tick"]}')
    return 0
