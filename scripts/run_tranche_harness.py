#!/usr/bin/env python3
"""Run the deterministic W>=2 CPU tranche-controller harness and write its JSON receipt.

Qualification tool, not a production path: fake native/evaluator CPU
children, scripted Supervisor/operator stub, real TrancheController and
controller loop. No GPU, no LLM. Run it on a compute node (with your site's
account/partition options), e.g.

  srun --cpus-per-task=4 --mem=16G --time=00:20:00 \
      env PYTHONPATH=$PWD python scripts/run_tranche_harness.py --out harness_receipt.json

Exit status 0 only when every scenario passed.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trex.tests.fixtures.tranche_harness import SCENARIOS, run_all  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="receipt JSON path")
    parser.add_argument("--workdir", type=Path, help="scratch directory for the fixture archives")
    parser.add_argument("--scenario", action="append", choices=sorted(SCENARIOS), help="run only these scenarios")
    args = parser.parse_args(argv)
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="tranche_harness_"))
    receipt = run_all(workdir, args.scenario)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str))
    for result in receipt["scenarios"]:
        failed = [c["check"] for c in result["checks"] if not c["pass"]]
        print(f"{'PASS' if result['passed'] else 'FAIL'} {result['scenario']} ({result['wall_s']} s)"
              + (f" failed={failed}" if failed else "") + (f" error={result['error'][:300]}" if result["error"] else ""))
    print(f"receipt={args.out} sha256={receipt['receipt_sha256']} passed={receipt['passed']}")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
