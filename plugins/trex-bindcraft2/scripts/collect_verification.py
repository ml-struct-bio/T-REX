"""Persist bounded verification evidence, without changing either T-REX host."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, required=True)
parser.add_argument("--job-id", required=True)
args = parser.parse_args()
root = args.results.resolve()
plugin = Path(__file__).resolve().parents[1]
report = {"recorded_at": datetime.now(timezone.utc).isoformat(), "gpu_smoke_job": args.job_id,
          "tests": {}, "plugin_files": {}}
for path in sorted(root.glob("*.xml")):
    suite = ET.parse(path).getroot()
    report["tests"][path.name] = {
        "tests": sum(1 for _ in suite.iter("testcase")),
        "failures": sum(1 for _ in suite.iter("failure")),
        "errors": sum(1 for _ in suite.iter("error")),
        "skipped_or_xfailed": sum(1 for _ in suite.iter("skipped")),
        "failing_tests": [f"{test.attrib.get('classname')}::{test.attrib.get('name')}"
                          for test in suite.iter("testcase") if test.find("failure") is not None],
    }
for path in sorted((plugin / "src/trex_bindcraft2").glob("*.py")):
    report["plugin_files"][str(path.relative_to(plugin))] = hashlib.sha256(path.read_bytes()).hexdigest()
audit = subprocess.run([sys.executable, str(plugin / "scripts/frozen_audit.py"), "check",
                        "--manifest", str(root / "frozen_hosts_before.json")],
                       capture_output=True, text=True, check=False)
report["host_audit"] = {"returncode": audit.returncode, "result": json.loads(audit.stdout)}
queue = subprocess.run(["squeue", "-j", args.job_id, "-h", "-o", "%i %T %M %R"],
                       capture_output=True, text=True, check=False)
report["queue_at_recording"] = queue.stdout.strip()
backend = Path(os.environ["TREX_BINDCRAFT2_REPO"])
freeze = subprocess.run(["uv", "pip", "freeze", "--python",
                         str(backend / ".venv/bin/python")], capture_output=True, text=True, check=True)
(root / "bindcraft2_environment.lock.txt").write_text(freeze.stdout)
report["backend_revision"] = subprocess.check_output(
    ["git", "-C", str(backend), "rev-parse", "HEAD"], text=True).strip()
report["backend_tracked_diff"] = subprocess.check_output(
    ["git", "-C", str(backend), "diff", "HEAD", "--name-only"], text=True).strip()
(root / "verification_summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, indent=2, sort_keys=True))
raise SystemExit(audit.returncode)
