"""Check a method family's preflight, or prepare an inspectable worker command without launching it."""
from __future__ import annotations
import argparse
import json
import re
import shlex
from pathlib import Path
from ..backend_extensions import BackendLaunchContext
from ..schemas import ActionCandidate, TargetConstraint
from .adapters import build_launch, preflight
from .contracts import write_json

_SHELL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("family")
    prepare = commands.add_parser("prepare", help="Write a command; does not launch or submit")
    prepare.add_argument("--family", required=True)
    prepare.add_argument("--target-pdb", type=Path, required=True)
    prepare.add_argument("--target-id", required=True)
    prepare.add_argument("--target-chain", default="A")
    prepare.add_argument("--hotspot", action="append", default=[])
    prepare.add_argument("--parent-pdb", type=Path)
    prepare.add_argument("--parent-result-id", default="")
    prepare.add_argument("--lengths", type=int, nargs=2, default=[60, 200])
    prepare.add_argument("--candidate-id", required=True, help="Unique ID determines the recorded backend seed")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--qualification-smoke", action="store_true",
                         help="Operator smoke only: allow preparation before GPU qualification")
    args = parser.parse_args(argv)
    if args.command == "check":
        try:
            ok, message = preflight(args.family)
        except ImportError as exc:
            # An installed wheel has no checkout plugins/ tree: a provider package that is
            # not installed is a failed check, reported like any other.
            ok, message = False, f"{type(exc).__name__}: {exc}"
        print(json.dumps({"family": args.family, "ok": ok, "message": message}))
        return 0 if ok else 1
    candidate = ActionCandidate(
        candidate_id=args.candidate_id, hypothesis_refs=[], parent_result_id=args.parent_result_id or None,
        method_family=args.family,
        config_delta={})
    context = BackendLaunchContext(
        candidate=candidate, output_root=args.output,
        target=TargetConstraint(args.target_id, "protein", chain_ids=[args.target_chain], hotspots=args.hotspot),
        target_pdb=args.target_pdb, gpu_id="0", length_range=tuple(args.lengths),
        parent_pdb=args.parent_pdb, parent_result_id=args.parent_result_id,
        target_chains_csv=args.target_chain)
    command = build_launch(context, qualification_smoke=args.qualification_smoke)
    write_json(args.output / "command.json", {
        "argv": list(command.argv), "cwd": str(command.cwd), "env": dict(command.env),
        "submitted": False, "GPU_qualification": "pending"})
    # This file is a launch artifact, never executed by prepare. Slurm owns time/GPU allocation.
    shell = "#!/usr/bin/env bash\nset -euo pipefail\n"
    shell += "cd -- " + shlex.quote(str(command.cwd)) + "\n"
    for name, value in command.env.items():
        # Exported bash functions (e.g. BASH_FUNC_module%%) are not shell identifiers;
        # `export` rejects them under set -e.
        if not _SHELL_NAME.fullmatch(name):
            continue
        shell += "export " + name + "=" + shlex.quote(value) + "\n"
    shell += "exec " + shlex.join(command.argv) + "\n"
    (args.output / "worker.sh").write_text(shell)
    print(args.output / "command.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
