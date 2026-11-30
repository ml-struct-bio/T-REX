"""Record/check host file contents without changing either host or Git index."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def snapshot(root):
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
    ).decode().split("\0")
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in sorted(set(names))
        if name and not name.startswith("plugins/trex-bindcraft2/")
        and (root / name).is_file()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("record", "check"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--roots", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "record":
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x") as handle:
            json.dump({str(root.resolve()): snapshot(root.resolve()) for root in args.roots},
                      handle, indent=2, sort_keys=True)
        print(f"Recorded frozen hosts: {args.manifest}")
    else:
        old = json.loads(args.manifest.read_text())
        differences = {}
        for root, before in old.items():
            after = snapshot(Path(root))
            changes = [name for name in sorted(before.keys() | after.keys())
                       if before.get(name) != after.get(name)]
            if changes:
                differences[root] = changes
        print(json.dumps({"frozen_hosts_unchanged": not differences,
                          "differences": differences}, indent=2))
        raise SystemExit(bool(differences))


if __name__ == "__main__":
    main()
