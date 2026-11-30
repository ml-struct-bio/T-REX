#!/usr/bin/env python3
"""Freeze a dedicated installed Proton runtime; run with that environment's Python.

Installation is separate and must use the pinned upstream commit. This
manifest is an integrity receipt, never a qualification or PH-parent receipt.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trex.proton.contracts import UPSTREAM_COMMIT, ENGINE_SHA256, VOCAB_SHA256, CHECKPOINT_SHA256
from trex.proton.runner import package_versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment-lock", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    engine = root / "foundry/models/mpnn/src/mpnn/inference_engines/potts_mpnn_ph.py"
    vocab = root / "foundry/models/mpnn/src/mpnn/transforms/extended_vocab_v6.py"
    checkpoint = root / "checkpoints/potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt"
    hbplus = root / "hbplus/hbplus/hbplus"
    for p, expected in [(engine, ENGINE_SHA256), (vocab, VOCAB_SHA256), (checkpoint, CHECKPOINT_SHA256)]:
        if sha(p) != expected:
            raise ValueError(f"Incorrect pinned content: {p}")
    if importlib.metadata.version("xgboost") != "2.1.4" or importlib.metadata.version("scikit-learn") != "1.8.0":
        raise ValueError("Match the pinned EV6 pickle's XGBoost 2.1.4 and sklearn 1.8.0")
    files = {str(p): sha(p) for p in (root / "foundry").rglob("*")
             if p.is_file() and p.suffix in {".py", ".json", ".pkl", ".toml"}}
    for p in (checkpoint, hbplus, args.environment_lock.resolve(), root / "upstream.tar.gz", root / "hbplus_repo.tar.gz"):
        files[str(p)] = sha(p)
    rc = Path.home() / ".hbplusrc"
    manifest = {"schema": "trex.proton-runtime.v1", "upstream_commit": UPSTREAM_COMMIT,
                "engine": str(engine), "vocab": str(vocab), "checkpoint": str(checkpoint),
                "hbplus": str(hbplus), "files": files, "package_versions": package_versions(),
                "hbplus_home_rc_sha256": sha(rc) if rc.exists() else None,
                "sources": {"proton": f"https://github.com/christian-creator/ProtonPottsMPNN/tree/{UPSTREAM_COMMIT}",
                            "hbplus": "https://github.com/RomanLas/HBPLUS",
                            "hbplus_official_download": "https://www.ebi.ac.uk/thornton-srv/software/HBPLUS/download.html"},
                "hbplus_build": "make -j2; gcc -O3; upstream Makefile unchanged",
                "qualification_status": "unqualified"}
    with args.output.open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=2); f.write("\n")
    print(json.dumps({"files": len(files), "manifest_sha256": sha(args.output)}))


if __name__ == "__main__":
    main()
