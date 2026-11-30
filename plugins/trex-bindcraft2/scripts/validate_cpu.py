"""CPU tests with an audit of the actual imported host and plugin modules."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--host-root", type=Path, required=True)
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--suite", choices=("plugin", "host"), required=True)
args = parser.parse_args()
host = args.host_root.resolve()
plugin = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(host), str(plugin / "src")]
os.environ["PYTHONPATH"] = os.pathsep.join([str(host), str(plugin / "src")])
os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", TREX_DISABLE_ENTRYPOINT_BACKENDS="1",
                  TREX_BACKEND_PLUGINS="")
os.environ.pop("TREX_BINDCRAFT2_TARGET_PROFILE", None)
sys.dont_write_bytecode = True
import trex
import pytest

if Path(trex.__file__).resolve().parent != host / "trex":
    raise SystemExit(f"Wrong host imported: {trex.__file__}")
args.output_root.mkdir(parents=True, exist_ok=True)
test_dir = plugin / "tests" if args.suite == "plugin" else host / "trex/tests"
code = pytest.main(["-q", "-p", "no:cacheprovider", str(test_dir),
                    "--junitxml=" + str(args.output_root / f"{args.suite}.xml")])
origins, wrong = {}, {}
for name, module in sorted(sys.modules.items()):
    if name == "trex" or name.startswith("trex.") or name == "trex_bindcraft2" or name.startswith("trex_bindcraft2."):
        location = getattr(module, "__file__", None)
        if not location:
            continue
        path = Path(location).resolve()
        expected = plugin / "src" if name.startswith("trex_bindcraft2") else host / "trex"
        origins[name] = str(path)
        if not path.is_relative_to(expected):
            wrong[name] = str(path)
report = {"suite": args.suite, "pytest_exit_code": int(code), "host_root": str(host),
          "host_revision": subprocess.check_output(["git", "-C", str(host), "rev-parse", "HEAD"], text=True).strip(),
          "python": sys.executable, "module_origins": origins, "unexpected_origins": wrong,
          "gpu_inference_launched": False, "llm_calls": 0}
(args.output_root / f"{args.suite}_imports.json").write_text(json.dumps(report, indent=2) + "\n")
raise SystemExit(3 if wrong else code)
