#!/usr/bin/env python3
"""Report skipped tests from a pytest JUnit XML file and enforce an optional budget.

Skips hide coverage: a missing extra, a fixture that silently stops applying or an
environment guard that grows can turn a test suite green without running it. CI sets
a budget (the expected count for its configuration); exceeding it fails the check and
prints the skip reasons, grouped.
"""

from __future__ import annotations

import argparse
import collections
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path


def skipped(report: Path) -> list[tuple[str, str]]:
    """``(test id, reason)`` for every skipped test case in ``report``."""
    rows = []
    for case in ElementTree.parse(report).getroot().iter("testcase"):
        marker = case.find("skipped")
        if marker is not None:
            test_id = f"{case.get('classname', '')}::{case.get('name', '')}"
            rows.append((test_id, (marker.get("message") or "").strip()))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="pytest --junitxml output")
    parser.add_argument("--max-skipped", type=int, default=None,
                        help="fail when more tests were skipped (default: report only)")
    args = parser.parse_args(argv)
    rows = skipped(args.report)
    budget = "no budget" if args.max_skipped is None else f"budget {args.max_skipped}"
    print(f"Skipped tests: {len(rows)} ({budget}).")
    if args.max_skipped is None or len(rows) <= args.max_skipped:
        return 0
    reasons = collections.Counter(reason for _, reason in rows)
    print(f"ERROR: {len(rows)} skipped tests exceed the budget of {args.max_skipped}. Reasons:",
          file=sys.stderr)
    for reason, count in reasons.most_common():
        print(f"  {count:4d}  {reason}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
