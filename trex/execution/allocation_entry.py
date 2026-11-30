"""Record a Slurm allocation before launch verification or model startup.

This receipt contains scheduler facts only. It grants no campaign authority and
does not initialize the scientific ledger.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from ..identity import atomic_json, digest, exclusive_lock
from .allocation_accounting import _receipt, load_entry_receipts, read_slurm

SCHEMA = "trex.allocation-entry"


def record(archive_root, *, reader=None, job_id=None):
    """Idempotently preserve one exact scheduler allocation's entry facts."""
    root = Path(archive_root)
    identity = str(job_id or os.environ.get("SLURM_JOB_ID", ""))
    if not re.fullmatch(r"\d+(?:_\d+)?", identity):
        raise ValueError("An exact Slurm allocation identity is required")
    value = _receipt((reader or read_slurm)(identity), identity)
    source = value.get("source", "scheduler_receipt")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Allocation receipt source is missing")
    body = {"schema": SCHEMA, "job_id": identity, "start": value["start"],
            "allocated_gpu_count": value["allocated_gpu_count"],
            "source": source}
    path = root / "allocation_receipts" / (digest({"job_id": identity, "start": body["start"]}) + ".json")
    with exclusive_lock(path.parent / ".lock"):
        for existing in load_entry_receipts(root):
            if (existing["job_id"], existing["start"]) != (identity, body["start"]):
                continue
            if existing["allocated_gpu_count"] != body["allocated_gpu_count"]:
                raise ValueError("Recorded allocation GPU count differs from scheduler")
            # Environment metadata may mature into a scheduler receipt. Preserve
            # the immutable entry and verify the active scheduler fact on begin.
            return {**existing, "sha256": digest(existing)}
        result = {**body, "sha256": digest(body)}
        atomic_json(path, result)
        return result


def load(archive_root):
    """Read verified entry bodies through the allocation accounting boundary."""
    return load_entry_receipts(Path(archive_root))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--archive-root", required=True)
    args = parser.parse_args(argv)
    value = record(args.archive_root)
    print(json.dumps({"allocation_entry": value["job_id"], "start": value["start"],
                      "allocated_gpu_count": value["allocated_gpu_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
