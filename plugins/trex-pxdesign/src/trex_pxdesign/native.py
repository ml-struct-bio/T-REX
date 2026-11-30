"""Exact target conditioning and checked recovery of native PXDesign outputs."""
from __future__ import annotations

import csv
import json
import math
import time
import re
import subprocess
from pathlib import Path

from trex.methods.contracts import complex_identity, inside, sha256, write_json, translate_hotspots
from trex.methods.worker import publish

from .adapter import msa_provenance
from .msa import target_msas, alignment_provenance

TASK = "trex_design"
NATIVE_METRICS = ("af2_iptm", "af2_ipAE", "af2_plddt", "ptx_iptm", "ptx_iptm_binder",
                  "ptx_plddt", "ptx_ptm_binder", "af2_complex_pred_design_rmsd")
# Upstream extended-preset success flags in summary.csv (one boolean column per native filter).
UPSTREAM_PASS_COLUMNS = ("AF2-IG-easy-success", "AF2-IG-success", "Protenix-success", "Protenix-basic-success")


def upstream_counts(rows, limit):
    """Launch-level counts of the full hashed upstream table.

    Published on every ranked output as plugin-prefixed native metrics (never strict/SU):
    how many samples upstream ranked, how many passed any upstream success filter, how
    many of those passes lie beyond the ranks sent to canonical L, and that rank bound.
    Pass counts are omitted (unknown, never zero) when the table has no success column.
    """
    columns = [c for c in UPSTREAM_PASS_COLUMNS if rows and c in rows[0]]
    counts = {"upstream_ranked_count": len(rows), "return_topk": limit}
    if columns:
        passing = [int(row["rank"]) for row in rows
                   if any(str(row.get(c, "")).strip().lower() == "true" for c in columns)]
        counts.update(upstream_pass_count=len(passing),
                      upstream_pass_count_beyond_topk=sum(rank > limit for rank in passing))
    return counts, columns


def prepare_input(root, launch):
    target = launch["target"]
    runtime = launch["runtime"]
    entries = target.get("chains", [target])
    msas = target_msas(runtime, target)
    for entry in entries:
        if len(entry["sequence"]) != len(entry["residue_numbers"]):
            raise ValueError("Incomplete target residue map")
    if translate_hotspots(launch["hotspots_author"], target) != launch["hotspots_sequence"]:
        raise ValueError("PXDesign hotspot mapping mismatch")
    by_chain = {entry["chain"]: entry for entry in entries}
    author_numbers = {chain: [] for chain in by_chain}
    for token, mapped in zip(launch["hotspots_author"], launch["hotspots_sequence"]):
        match = re.fullmatch(r"([A-Za-z0-9])([1-9][0-9]*)", token)
        if not match or match[1] not in by_chain:
            raise ValueError("PXDesign hotspot chain mismatch")
        number = int(match[2])
        by_chain[match[1]]["residue_numbers"].index(number)
        author_numbers[match[1]].append(number)
    lo, hi = launch["length_range"]
    # PXDesign takes exactly one binder length. The controller records an
    # explicit exact request (trex.length_policy, trex_length_request.json);
    # a range is rejected here instead of being collapsed to a hidden midpoint.
    if lo != hi:
        raise ValueError(f"PXDesign requires an exact binder length request; got range {lo}..{hi}")
    length = lo
    # Checked before anything is written: an undeclared/inconsistent target MSA mode fails closed.
    provenance, topk = msa_provenance(runtime), return_topk(launch)
    input_path = root / "pxdesign_input.yaml"
    # JSON strings are YAML scalars, so this avoids a host-side PyYAML dependency.
    lines = [f"task_name: {TASK}", "target:",
             f"  file: {json.dumps(str(inside(root, target['file'])))}",
             "  chains:"]
    for chain in by_chain:
        lines.extend([f"    {chain}:", f"      msa: {json.dumps(str(Path(msas[chain]['msa_dir']).resolve()))}"])
        if author_numbers[chain]:
            lines.append("      hotspots: " + json.dumps(author_numbers[chain]))
    lines.append(f"binder_length: {length}")
    input_path.write_text("\n".join(lines) + "\n")
    write_json(root / "pxdesign_input_metadata.json", {
        "target_sha256": target["sha256"], "target_sequence": target["sequence"],
        "target_chain": target["chain"], "target_crop": None,
        "hotspots_author": launch["hotspots_author"],
        "hotspots_sequence": launch["hotspots_sequence"],
        "binder_length": length, "binder_length_choice": "exact_request",
        "target_msas": {chain: {**record, "provenance": alignment_provenance(record)}
                        for chain, record in msas.items()},
        **({"msa_dir": str(Path(runtime["msa_dir"]).resolve())} if "msa_dir" in runtime else {}),
        "diffusion_steps": diffusion_steps(launch),
        "msa_provenance": provenance, "return_topk": topk,
        "sample_count": launch["count"], "seed": launch["seed"]})
    return {"yaml": input_path.name, "metadata": "pxdesign_input_metadata.json"}


def return_topk(launch):
    """Ranked outputs per launch: the official extended preset keeps 5 (presets.py:23).

    Never more than the raw samples drawn; the controller reserves canonical L for
    exactly this many ranked outputs (output bound parameter return_topk)."""
    value = launch.get("search_parameters", {}).get("return_topk", 5)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Invalid PXDesign return_topk {value!r}")
    return min(value, launch["count"])


def diffusion_steps(launch):
    from trex.methods.capability import normalize_category
    from .adapter import definition
    parameters = launch.get("method_definition", definition().spec)["parameters"]
    spec = parameters.get("nsteps", definition().spec["parameters"]["nsteps"])
    value = launch.get("search_parameters", {}).get("nsteps", spec["default"])
    return normalize_category(value, spec["values"])


def command(root, launch):
    runtime = launch["runtime"]
    return [runtime["python"], "-m", "pxdesign.runner.cli", "pipeline",
            "--preset", "extended", "-i", str(root / "pxdesign_input.yaml"),
            "-o", str(root / "native"), "--N_sample", str(launch["count"]),
            "--N_step", str(diffusion_steps(launch)), "--N_max_runs", "1", "--return_topk",
            str(return_topk(launch)), "--seeds", str(launch["seed"]),
            "--dtype", "bf16", "--use_fast_ln", "True",
            "--use_deepspeed_evo_attention", "True",
            "--load_checkpoint_dir", runtime["checkpoint_dir"],
            "--eval.binder.tools.ptx.load_checkpoint_dir",
            runtime["protenix_checkpoint_dir"]]


def _parsed_target_identity(root, launch):
    files = list((root / "parsed_target").glob("*_parsed_target.cif"))
    if len(files) != 1:
        raise ValueError("PXDesign parse-target did not produce exactly one parsed target")
    # Upstream's visualization CIF omits B_iso_or_equiv. Biopython's structure
    # parser requires it, so verify the actual CA atom records directly.
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.SeqUtils import seq1
    cif = MMCIF2Dict(str(files[0]))
    columns = ("_atom_site.group_PDB", "_atom_site.label_atom_id",
               "_atom_site.label_asym_id", "_atom_site.label_seq_id",
               "_atom_site.label_comp_id", "_atom_site.Cartn_x",
               "_atom_site.Cartn_y", "_atom_site.Cartn_z")
    rows = list(zip(*(cif[key] for key in columns), strict=True))
    ca = [row for row in rows if row[0] == "ATOM" and row[1] == "CA"]
    groups = {}
    for row in ca:
        groups.setdefault(row[2], []).append(row)
    sequences = ["".join(seq1(row[4], undef_code="X") for row in rows) for rows in groups.values()]
    coordinates_valid = all(math.isfinite(float(value)) for row in ca for value in row[5:])
    numbering_valid = all([int(row[3]) for row in rows] == list(range(1, len(rows)+1)) for rows in groups.values())
    if (not numbering_valid or not coordinates_valid or sequences != launch["target"]["sequence"].split("|")):
        raise ValueError("PXDesign parsed target differs from the full official sequence")
    return files[0]


def run_pxdesign(root, launch):
    runtime = launch["runtime"]
    input_path = root / "pxdesign_input.yaml"
    check = subprocess.run([runtime["python"], "-m", "pxdesign.runner.cli",
                            "check-input", "--yaml", str(input_path)],
                           cwd=runtime["repo"], capture_output=True, text=True)
    if check.returncode:
        raise ValueError("PXDesign check-input rejected target: " + check.stderr[-2000:])
    parsed_dir = root / "parsed_target"
    parsed_dir.mkdir(exist_ok=True)
    parsed = subprocess.run([runtime["python"], "-m", "pxdesign.runner.cli",
                             "parse-target", "--yaml", str(input_path),
                             "-o", str(parsed_dir)],
                            cwd=runtime["repo"], capture_output=True, text=True)
    if parsed.returncode:
        raise ValueError("PXDesign parse-target failed: " + parsed.stderr[-2000:])
    _parsed_target_identity(root, launch)
    write_json(root / "native_running.json", {"command": command(root, launch), "seed": launch["seed"]})
    log_path = root / "native_pipeline.log"
    with log_path.open("w") as log:
        result = subprocess.run(command(root, launch), cwd=runtime["repo"],
                                stdout=log, stderr=subprocess.STDOUT)
    write_json(root / "native_terminal.json", {"returncode": result.returncode,
                                                 "log_sha256": sha256(log_path)})
    collect_pxdesign(root, launch)
    if result.returncode:
        tail = log_path.read_text(errors="replace")[-2000:]
        raise RuntimeError(f"PXDesign extended pipeline exited {result.returncode}: {tail}")
    if not list(root.glob("completed_*.json")):
        rejected = root / "rejected_outputs.json"
        detail = rejected.read_text()[-1500:] if rejected.exists() else "no ranked output"
        raise RuntimeError("PXDesign returned no valid full-target ranked binder: " + detail)


def _native_metrics(row):
    values = {}
    for key in NATIVE_METRICS:
        raw = row.get(key, "")
        if raw not in (None, ""):
            value = float(raw)
            if math.isfinite(value):
                values[key] = value
    if not values:
        raise ValueError("Selected PXDesign row contains no finite native AF2/Protenix metrics")
    return values


def collect_pxdesign(root, launch):
    summary = root / "native" / "design_outputs" / TASK / "summary.csv"
    if not summary.is_file():
        return
    # The upstream summary is written after selected structures. During a live
    # run, wait for a stable file; this also recovers it after a worker timeout.
    if (root / "native_running.json").exists() and not (root / "native_terminal.json").exists():
        if time.time() - summary.stat().st_mtime < 5:
            return
    before = sha256(summary)
    with summary.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if sha256(summary) != before:
        return
    limit = return_topk(launch)
    # Upstream (PXDesign f788441, runner/helpers.py "Save a full summary CSV") ranks and lists
    # EVERY sample of the launch in summary.csv; its --return_topk is parsed but never applied
    # (official N_sample 500 -> 500 rows). The output bound is applied here: ranks
    # 1..return_topk (official 5) go to canonical AF2; the rest stay in the hashed upstream table.
    # A table with more rows than raw samples drawn, or with missing/duplicate ranks, fails closed.
    if not rows or len(rows) > launch["count"]:
        raise ValueError("PXDesign ranked summary is empty or exceeds the requested sample count")
    ranks = [int(row["rank"]) for row in rows]
    if sorted(ranks) != list(range(1, len(rows) + 1)):
        raise ValueError("PXDesign ranked summary has missing or duplicate ranks")
    upstream_ranked_outputs = len(rows)
    counts, pass_columns = upstream_counts(rows, limit)
    rows = sorted(rows, key=lambda row: int(row["rank"]))[:limit]
    seen = set()
    rejected = []
    for row in rows:
        rank = int(row["rank"])
        if rank in seen or not 1 <= rank <= limit:
            raise ValueError("Duplicate or invalid PXDesign rank")
        seen.add(rank)
        index = rank - 1
        if (root / f"completed_{index:04d}.json").exists():
            continue
        try:
            if row["task_name"] != TASK:
                raise ValueError("PXDesign summary contains another task")
            binder = row["sequence"].strip().upper()
            lo, hi = launch["length_range"]
            if not (lo <= len(binder) <= hi) or not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", binder):
                raise ValueError("PXDesign binder has invalid sequence or length")
            selected = inside(summary.parent, row["chosen_struct_path"])
            if not selected.is_file():
                raise ValueError("PXDesign selected structure is missing")
            native_identity = complex_identity(selected, launch["target"]["sequence"], binder)
            metrics = {**_native_metrics(row), **counts}
            publish(root, launch, index, binder, selected, metrics, {
                "diffusion_steps": diffusion_steps(launch),
                "native_selection": {"rank": rank,
                    "chosen_struct_type": row.get("chosen_struct_type"),
                    "chosen_struct_path": str(selected.relative_to(root)),
                    "target_chain": native_identity["target_chain"],
                    "binder_chain": native_identity["binder_chain"]},
                "native_row": row,
                "native_evaluation": "PXDesign extended AF2-IG/Protenix; canonical T-REX AF2 pending",
                "requested_samples": launch["count"], "ranked_outputs": len(rows),
                "upstream_ranked_outputs": upstream_ranked_outputs,
                "upstream_pass_definition": {"any_true_of": pass_columns, "counts": counts},
            }, [summary, root / "pxdesign_input.yaml",
                root / "pxdesign_input_metadata.json", selected])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected.append({"rank": rank, "reason": f"{type(exc).__name__}: {exc}"})
    if rejected:
        write_json(root / "rejected_outputs.json", rejected)
