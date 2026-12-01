"""Install reviewed backend observability fixes on an explicitly chosen checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from .resource_paths import publication_data_path


def manifest():
    root = Path(__file__).resolve().parents[1]
    return json.loads(publication_data_path(root, "config/reproducibility/runtime_overlays.json").read_text())


def overlay_applied(name: str, checkout: Path) -> bool:
    """True when every file of the overlay is in its recorded applied state."""
    specification = manifest()["overlays"][name]
    checkout = checkout.resolve()
    for relative, hashes in specification["files"].items():
        path = (checkout / relative).resolve()
        if not path.is_relative_to(checkout) or not path.is_file():
            return False
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes["after_sha256"]:
            return False
    return True


def overlay_files(name: str) -> set[str]:
    return set(manifest()["overlays"][name]["files"])


def apply_overlay(name: str, checkout: Path):
    specification = manifest()["overlays"][name]
    checkout = checkout.resolve()
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if head != specification["base_commit"]:
        raise ValueError(f"{name}: wrong base commit {head}; required {specification['base_commit']}")
    before = after = True
    for relative, hashes in specification["files"].items():
        path = (checkout / relative).resolve()
        if not path.is_relative_to(checkout):
            raise ValueError(f"Overlay path escapes checkout: {relative}")
        observed = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        before &= observed == hashes["before_sha256"]
        after &= observed == hashes["after_sha256"]
    if after:
        return "already_applied"
    if not before:
        raise ValueError(f"{name}: unrecognized or partial changes; preserve checkout and use a fresh base")
    root = Path(__file__).resolve().parents[1]
    patch = publication_data_path(root, "external/patches/" + specification["patch"])
    if hashlib.sha256(patch.read_bytes()).hexdigest() != specification["patch_sha256"]:
        raise ValueError("Packaged overlay hash mismatch")
    command = ["git", "-C", str(checkout), "apply"]
    subprocess.run(command + ["--check", str(patch)], check=True)
    subprocess.run(command + [str(patch)], check=True)
    # Check helpers as well as tracked changes, since git diff omits new files.
    for relative, hashes in specification["files"].items():
        if hashlib.sha256((checkout / relative).read_bytes()).hexdigest() != hashes["after_sha256"]:
            raise ValueError(f"Overlay verification failed: {relative}")
    return "applied"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=sorted(manifest()["overlays"]))
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    print(apply_overlay(args.backend, args.checkout))


if __name__ == "__main__":
    main()
