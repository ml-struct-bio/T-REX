"""Opt-in interpreter wrapper for a pinned, officially generated ArcRefine MSA.

Invoked by a private TREX_ARCREFINE_PYTHON shim, not the backend. The pinned
upstream code and optimization arguments remain unchanged. See docs/running.md.
This file deliberately uses only stdlib until entering the upstream runtime.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys


def checked_msas(manifest: Path, sha256: str, config: Path) -> dict[str, Path]:
    payload = manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError("ArcRefine MSA manifest hash differs from the wrapper pin")
    data = json.loads(payload)
    if data.get("generator") != "boltz.main.compute_msa" or data.get("pairing_strategy") != "greedy":
        raise ValueError("Expected official Boltz compute_msa output with greedy pairing")
    expected = {t["sequence"] for t in json.loads(config.read_text())["targets"] if t.get("use_msa", True)}
    msas = {}
    for row in data["msas"]:
        sequence = row["sequence"]
        if sequence in msas:
            raise ValueError("Duplicate target sequence in MSA manifest")
        path = (manifest.parent / row["path"]).resolve()
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError("ArcRefine target MSA hash mismatch")
        reader = csv.DictReader(io.StringIO(content.decode("utf-8")))
        first = next(reader, None)
        if reader.fieldnames != ["key", "sequence"] or first is None or first["sequence"] != sequence:
            raise ValueError("ArcRefine target MSA query does not match its sequence")
        msas[sequence] = path
    if set(msas) != expected:
        raise ValueError("Pinned MSA entity set differs from this ArcRefine target; prepare its official MSA first")
    return msas


def cached_chain_yaml(original, msas: dict[str, Path]):
    """Inject only the MSA path; preserve binder msa: empty and native YAML."""
    def chain_yaml(chain_name, chain):
        raw = original(chain_name, chain)
        if chain.use_msa:
            path = msas.get(chain.sequence)
            if path is None:
                raise ValueError("No pinned official MSA for this ArcRefine target sequence")
            # A JSON string is also a YAML quoted scalar (safe for paths with spaces).
            raw += "\n        msa: " + json.dumps(str(path))
        return raw
    return chain_yaml


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("native", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    native = args.native[1:] if args.native[:1] == ["--"] else args.native
    if len(native) < 3 or native[:2] != ["-m", "structural_carryover.cli"]:
        parser.error("This wrapper supports -m structural_carryover.cli CONFIG [native options] only")
    try:
        msas = checked_msas(args.manifest, args.manifest_sha256, Path(native[2]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if "--validate-only" not in native[3:]:
        import mosaic.models.boltz2 as boltz2
        boltz2.chain_yaml = cached_chain_yaml(boltz2.chain_yaml, msas)
    sys.argv = [native[1], *native[2:]]
    runpy.run_module(native[1], run_name="__main__")


if __name__ == "__main__":
    main()
