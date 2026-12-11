"""Native BoltzGen pipeline -> its final design set published for canonical AF2."""
from __future__ import annotations
import csv
import math
from pathlib import Path
import subprocess
import time
from trex.design_contracts import length_range
from trex.methods.contracts import complex_identity, inside, sha256, write_json

BUDGET = 4  # upstream --budget: size of the final quality and diversity set


def binding_positions(launch):
    """Author tokens -> BoltzGen residue indices (1-based label_seq per chain).

    For a PDB without SEQRES records, BoltzGen sets label_seq to the residue's
    order in its chain (data/parse/pdb_parser.py), so A105 in a chain starting at
    101 is binding residue 5."""
    by_chain = {entry["chain"]: entry for entry in launch["target"].get("chains", [launch["target"]])}
    positions = {}
    for token in launch["hotspots_author"]:
        entry = by_chain[token[0]]
        positions.setdefault(token[0], []).append(entry["residue_numbers"].index(int(token[1:])) + 1)
    return positions


def design_yaml(root, launch):
    target = launch["target"]
    entries = target.get("chains", [target])
    path = inside(root, target["file"])
    if path.suffix.lower() != ".pdb" or any(line.startswith("SEQRES") for line in path.read_text().splitlines()):
        raise ValueError("BoltzGen plugin needs a PDB target without SEQRES records")
    if len({entry["sequence"] for entry in entries}) != len(entries):
        raise ValueError("BoltzGen plugin does not support targets with identical chains")
    lo, hi = length_range(launch["length_range"])
    binder = next(c for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in {e["chain"] for e in entries})
    lines = ["entities:", "  - protein:", f"      id: {binder}", f"      sequence: {lo}..{hi}",
             "  - file:", f"      path: {path.name}", "      include:"]
    for entry in entries:
        lines += ["        - chain:", f"            id: {entry['chain']}"]
    positions = binding_positions(launch)
    if positions:
        lines.append("      binding_types:")
        for chain, residues in positions.items():
            lines += ["        - chain:", f"            id: {chain}",
                      f'            binding: "{",".join(map(str, residues))}"']
    return "\n".join(lines) + "\n"


def prepare(root, launch):
    path = root / "boltzgen_design.yaml"
    path.write_text(design_yaml(root, launch))
    return {path.name: sha256(path)}


def boltzgen_argv(root, launch):
    runtime = launch["runtime"]
    return [str(Path(runtime["python"]).parent / "boltzgen"), "run", str(root / "boltzgen_design.yaml"),
            "--output", str(root / "native"), "--protocol", "protein-anything",
            "--num_designs", str(launch["count"]), "--budget", str(BUDGET), "--cache", runtime["cache"]]


def run(root, launch):
    argv = boltzgen_argv(root, launch)
    write_json(root / "native_running.json", {"argv": argv})
    log = root / "native.log"
    with log.open("w") as handle:
        result = subprocess.run(argv, cwd=launch["runtime"]["repo"], stdout=handle, stderr=subprocess.STDOUT)
    write_json(root / "native_terminal.json", {"returncode": result.returncode, "log_sha256": sha256(log)})
    collect(root, launch)
    if result.returncode:
        raise RuntimeError(f"BoltzGen exited {result.returncode}: " + log.read_text(errors="replace")[-2000:])
    if not list(root.glob("completed_*.json")):
        raise RuntimeError("BoltzGen returned no final design")


def _metrics(row):
    metrics = {}
    for key, raw in row.items():
        if not key or "rank" in key or key in {"id", "num_design"}:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            metrics[key] = value
    return metrics


def collect(root, launch):
    """Upstream writes the final metrics table after copying the final structures."""
    from trex.methods.worker import publish
    final = Path(root) / "native" / "final_ranked_designs"
    table = final / f"final_designs_metrics_{BUDGET}.csv"
    if not table.is_file():
        return
    if not (Path(root) / "native_terminal.json").exists() and time.time() - table.stat().st_mtime < 5:
        return
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rejected = []
    for index, row in enumerate(rows):
        if (Path(root) / f"completed_{index:04d}.json").exists():
            continue
        try:
            found = sorted((final / f"final_{BUDGET}_designs").glob(f"rank*_{row['file_name']}"))
            if len(found) != 1:
                raise ValueError(f"{len(found)} final structures for {row['file_name']}")
            binder = complex_identity(found[0], launch["target"]["sequence"])["binder_sequence"]
            lo, hi = launch["length_range"]
            if not lo <= len(binder) <= hi:
                raise ValueError("binder outside the requested length range")
            publish(root, launch, index, binder, found[0], _metrics(row),
                    {"native_design": row["file_name"], "native_row": row,
                     "native_evaluation": "BoltzGen refolding and filtering; canonical T-REX AF2 pending"},
                    [table, Path(root) / "boltzgen_design.yaml"])
        except (OSError, ValueError, KeyError) as exc:
            rejected.append({"row": index, "reason": f"{type(exc).__name__}: {exc}"})
    if rejected:
        write_json(Path(root) / "rejected_outputs.json", rejected)
