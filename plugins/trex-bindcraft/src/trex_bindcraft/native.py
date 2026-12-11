"""Native BindCraft run -> every scored MPNN design published for canonical AF2."""
from __future__ import annotations
import csv
import math
import os
from pathlib import Path
import subprocess
import time
from trex.design_contracts import length_range
from trex.methods.contracts import inside, sha256, write_json


def settings(root, launch):
    lo, hi = length_range(launch["length_range"])
    return {"design_path": str(root / "native"), "binder_name": "trex",
            "starting_pdb": str(inside(root, launch["target"]["file"])),
            "chains": launch["target"]["chain"],
            # Upstream: null lets AF2 choose the site; tokens such as A56 are chain-specific.
            "target_hotspot_residues": ",".join(launch["hotspots_author"]) or None,
            "lengths": [lo, hi], "number_of_final_designs": launch["count"]}


def prepare(root, launch):
    path = root / "bindcraft_settings.json"
    write_json(path, settings(root, launch))
    return {path.name: sha256(path)}


def bindcraft_argv(root, launch):
    repo = Path(launch["runtime"]["repo"])
    advanced = launch.get("search_parameters", {}).get("advanced_settings", "default_4stage_multimer")
    return [launch["runtime"]["python"], "-u", str(repo / "bindcraft.py"),
            "--settings", str(root / "bindcraft_settings.json"),
            "--filters", str(repo / "settings_filters" / "default_filters.json"),
            "--advanced", str(repo / "settings_advanced" / f"{advanced}.json")]


def run(root, launch):
    argv = bindcraft_argv(root, launch)
    write_json(root / "native_running.json", {"argv": argv})
    log = root / "native.log"
    # As if the environment were activated: its bin (ffmpeg for upstream's animations) comes first.
    bin_dir = str(Path(launch["runtime"]["python"]).parent)
    env = {**os.environ, "PATH": bin_dir + os.pathsep + os.environ.get("PATH", "")}
    with log.open("w") as handle:
        result = subprocess.run(argv, cwd=launch["runtime"]["repo"], env=env,
                                stdout=handle, stderr=subprocess.STDOUT)
    write_json(root / "native_terminal.json", {"returncode": result.returncode, "log_sha256": sha256(log)})
    collect(root, launch)
    if result.returncode:
        raise RuntimeError(f"BindCraft exited {result.returncode}: " + log.read_text(errors="replace")[-2000:])
    if not list(root.glob("completed_*.json")):
        raise RuntimeError("BindCraft returned no scored MPNN design")


def _metrics(row, passed):
    metrics = {"passed_filters": 1.0 if passed else 0.0}
    for key, raw in row.items():
        if key and (key.startswith("Average_") or key == "MPNN_score") and key != "Average_InterfaceAAs":
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                metrics[key] = value
    return metrics


def collect(root, launch):
    """Publish each row of mpnn_design_stats.csv once its structure is copied.

    Upstream appends the row, then copies the best relaxed model to Accepted/ or
    Rejected/. A row whose copy is not there yet is collected on a later call."""
    from trex.methods.worker import publish
    native = Path(root) / "native"
    table = native / "mpnn_design_stats.csv"
    if not table.is_file():
        return
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    finished = (Path(root) / "native_terminal.json").exists()
    rejected = []
    for index, row in enumerate(rows):
        if (Path(root) / f"completed_{index:04d}.json").exists():
            continue
        if row.get("AdvancedSettings") is None:  # a row still being appended
            continue
        name = row["Design"]
        found = [(folder == "Accepted", path) for folder in ("Accepted", "Rejected")
                 for path in sorted((native / folder).glob(f"{name}_model[1-5].pdb"))]
        if len(found) != 1:
            if finished:
                rejected.append({"design": name, "reason": f"{len(found)} Accepted/Rejected structures"})
            continue
        passed, pdb = found[0]
        if not finished and time.time() - pdb.stat().st_mtime < 5:  # copy may be in progress
            continue
        try:
            lo, hi = launch["length_range"]
            if not lo <= len(row["Sequence"]) <= hi:
                raise ValueError("binder outside the requested length range")
            # The growing CSV is not a hashed file; its row is kept in the assessment.
            publish(root, launch, index, row["Sequence"], pdb, _metrics(row, passed),
                    {"native_design": name, "bindcraft_filters": "passed" if passed else "failed",
                     "native_row": row,
                     "native_evaluation": "BindCraft AF2/Rosetta; canonical T-REX AF2 pending"},
                    [Path(root) / "bindcraft_settings.json"])
        except (OSError, ValueError, KeyError) as exc:
            rejected.append({"design": name, "reason": f"{type(exc).__name__}: {exc}"})
    if rejected:
        write_json(Path(root) / "rejected_outputs.json", rejected)
