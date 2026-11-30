"""Pre-registered hotspot-atom calibration for RFD4-Proteina.

Arms differ only in the C_HOT atoms: every arm uses the plugin's own prepare/run/publish path, the
same runtime checks (runtime_config) and launch environment as a T-REX launch, identical seed, count
and settings; designs are paired by replicate index.

  generate  (RFD4 runtime python; PYTHONPATH = T-REX source + plugin src)
      python hotspot_calibration.py generate --target-pdb T.pdb --chains A --hotspot A56 ... \
          --length 50 120 --designs 64 --seed 0 --runtime methods_runtime.json --out DIR \
          --arm exposed_sidechain --arm terminal_sidechain --arm whole_residue \
          [--reference 'A56:CG,OH;A115:CG,SD;A123:CD2,OH']
  af2       (controller python with the installation environment; one GPU)
      python hotspot_calibration.py af2 --out DIR --indices 0-15
  analyze   (any python)
      python hotspot_calibration.py analyze --out DIR [--out DIR2 ...]

Coverage (primary): fraction of hotspot residues with any heavy atom within 4.5 A of any binder heavy
atom, on the published complex. Upstream-style obedience (fraction of marked atoms within 4.5 A) is a
within-arm diagnostic only. The decision rule in ``analyze`` is fixed before any data are seen.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import shutil

CONTACT_ANGSTROM = 4.5  # training hotspot distance (transforms/utils/ppi_utils.py:27)
BOOTSTRAP = 10000
REFERENCE_ARM = "upstream_reference"


def _arm_launch(target_pdb, chains, hotspots, length, designs, seed, runtime, rule):
    from trex.methods.contracts import digest, target_identity, translate_hotspots
    from trex_rfd4_proteina.adapter import definition
    target_pdb = Path(target_pdb)
    identity = target_identity(target_pdb, chains)
    task = {"family": "rfd4_proteina", "candidate_id": "hotspot_calibration",
            "method_provider": definition().provider, "target_id": "hotspot_calibration",
            "target": {**identity, "file": target_pdb.name}, "length_range": list(length),
            "hotspots_author": list(hotspots), "hotspots_sequence": translate_hotspots(list(hotspots), identity),
            "seed": seed, "count": designs, "parent": None, "protocol": {}, "runtime": runtime,
            "search_parameters": {"hotspot_atoms": rule}}
    task["protocol_sha256"] = digest(task["protocol"])
    return task


def _parse_reference(text):
    """'A56:CG,OH;A115:CG,SD' -> {'A56': ['CG', 'OH'], ...} (author numbering)."""
    out = {}
    for item in filter(None, (part.strip() for part in text.split(";"))):
        token, _, atoms = item.partition(":")
        if not re.fullmatch(r"[A-Za-z0-9][1-9][0-9]*", token) or not atoms:
            raise ValueError(f"Bad reference hotspot entry: {item!r}")
        out[token] = [a.strip() for a in atoms.split(",") if a.strip()]
    return out


def _apply_reference(root, task, reference):
    """Replace C_HOT with the given atoms (same mapping as the plugin: author -> label position)."""
    from trex.methods.contracts import read_protein, write_json
    if sorted(reference) != sorted(task["hotspots_author"]):
        raise ValueError("Reference atoms must cover exactly the arm's hotspot residues")
    entries = {e["chain"]: e for e in task["target"].get("chains", [task["target"]])}
    model = read_protein(root / task["target"]["file"])
    selections = []
    for token in task["hotspots_author"]:
        chain, number = token[0], int(token[1:])
        present = {a.get_id() for a in model[chain][(" ", number, " ")]}
        if not set(reference[token]) <= present:
            raise ValueError(f"Reference atoms absent from {token}: {sorted(set(reference[token]) - present)}")
        label = entries[chain]["residue_numbers"].index(number) + 1
        selections.append({"select": f"sel('{chain}/*/{label}/[{','.join(reference[token])}]')"})
    spec_path = root / "rfd4_input.json"
    spec = json.loads(spec_path.read_text())
    spec["binder"]["conditions"]["C_HOT"] = {"true": selections}
    write_json(spec_path, spec)
    info_path = root / "rfd4_hotspots.json"
    info = json.loads(info_path.read_text())
    info["rule"] = REFERENCE_ARM
    info["selections"] = [{"author": t, "atoms": reference[t]} for t in task["hotspots_author"]]
    write_json(info_path, info)


def generate(args):
    from trex.methods.contracts import runtime_config, write_json
    from trex_rfd4_proteina import native
    from trex_rfd4_proteina.adapter import definition, launch_environment
    # Same runtime checks (pinned revision, clean checkout) and launch environment as a T-REX
    # launch: offline hub (trex/methods/adapters.py build_launch) plus the adapter's environment.
    os.environ["TREX_METHODS_RUNTIME"] = str(Path(args.runtime).resolve())
    runtime = runtime_config("rfd4_proteina", definition=definition())
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    arms = list(args.arm) + ([REFERENCE_ARM] if args.reference else [])
    reference = _parse_reference(args.reference) if args.reference else None
    write_json(out / "calibration.json", {
        "target_pdb": str(Path(args.target_pdb).resolve()), "chains": args.chains, "hotspots": args.hotspot,
        "length": args.length, "designs": args.designs, "seed": args.seed, "arms": arms,
        "reference": reference, "contact_angstrom": CONTACT_ANGSTROM})
    for arm in arms:
        root = out / arm
        root.mkdir()
        target_file = root / ("target" + Path(args.target_pdb).suffix)
        shutil.copyfile(args.target_pdb, target_file)
        rule = "whole_residue" if arm == REFERENCE_ARM else arm
        task = _arm_launch(target_file, args.chains, args.hotspot, args.length, args.designs,
                           args.seed, runtime, rule)
        native.prepare(root, task)
        if arm == REFERENCE_ARM:
            _apply_reference(root, task, reference)
        write_json(root / "launch.json", task)
        os.environ.update(launch_environment(root, runtime))
        try:
            native.run(root, task)
        except RuntimeError as exc:  # recorded per arm; analysis counts missing designs as failures
            write_json(root / "arm_failure.json", {"arm": arm, "error": str(exc)[-2000:]})
        print(json.dumps({"arm": arm, "published": len(list(root.glob("completed_*.json")))}), flush=True)


def _contacts(pdb, task, atoms_by_token):
    """(coverage, obedience) for one published complex (canonical PDB: target chains first)."""
    from Bio.PDB import NeighborSearch
    from trex.methods.contracts import complex_identity, read_protein
    identity = complex_identity(pdb, task["target"]["sequence"])
    model = read_protein(pdb)
    binder = [a for a in model[identity["binder_chain"]].get_atoms() if a.element not in {"H", "D"}]
    search = NeighborSearch(binder)
    entries = task["target"].get("chains", [task["target"]])
    names = identity["target_chain"].split(",")
    covered, obeyed, marked = 0, 0, 0
    for token in task["hotspots_author"]:
        chain, number = token[0], int(token[1:])
        index = [e["chain"] for e in entries].index(chain)
        residue = model[names[index]][(" ", number, " ")]
        heavy = [a for a in residue if a.element not in {"H", "D"}]
        covered += any(search.search(a.coord, CONTACT_ANGSTROM) for a in heavy)
        for name in atoms_by_token[token]:
            if name in residue:
                marked += 1
                obeyed += bool(search.search(residue[name].coord, CONTACT_ANGSTROM))
    return covered / len(task["hotspots_author"]), (obeyed / marked if marked else None)


def _design_rows(root):
    task = json.loads((root / "launch.json").read_text())
    info = json.loads((root / "rfd4_hotspots.json").read_text())
    atoms_by_token = {s["author"]: s["atoms"] for s in info["selections"]}
    rows = {}
    for index in range(task["count"]):
        marker = root / f"completed_{index:04d}.json"
        if not marker.exists():
            rows[index] = {"index": index, "published": False, "coverage": 0.0, "obedience": None}
            continue
        completed = json.loads(marker.read_text())
        coverage, obedience = _contacts(root / completed["pdb"], task, atoms_by_token)
        rows[index] = {"index": index, "published": True, "coverage": coverage, "obedience": obedience,
                       "pdb": str(root / completed["pdb"]), "binder_sequence": completed["binder_sequence"]}
    return rows


def af2(args):
    """Canonical AF2 (af2_refold, canonical_af2_binder_aligned, seed 0) on a fixed paired subset of every arm."""
    import subprocess
    from trex.af2_observation import file_sha256, verify_observation
    from trex.backends.af2 import prepare_af2_refilter_launch
    from trex.campaign.runtime import RuntimePaths
    from trex.methods.contracts import complex_identity, write_json
    if os.environ.get("TREX_CANONICAL_OBSERVATION_PROFILE") != "canonical_af2_binder_aligned" or\
            os.environ.get("TREX_AF2_PROTOCOL") != "af2_refold":
        raise SystemExit("Set TREX_CANONICAL_OBSERVATION_PROFILE=canonical_af2_binder_aligned and TREX_AF2_PROTOCOL=af2_refold")
    out = Path(args.out)
    lo, hi = (int(x) for x in args.indices.split("-"))
    paths = RuntimePaths.from_environment()
    config = json.loads((out / "calibration.json").read_text())
    for arm in config["arms"]:
        root = out / arm
        task = json.loads((root / "launch.json").read_text())
        for index in range(lo, hi + 1):
            marker = root / f"completed_{index:04d}.json"
            dest = root / "af2" / f"{index:04d}"
            if not marker.exists() or (dest / "measured.json").exists():
                continue
            if dest.exists():  # an earlier attempt failed before measured.json: redo it from scratch
                shutil.rmtree(dest)
            pdb = root / json.loads(marker.read_text())["pdb"]
            identity = complex_identity(pdb, task["target"]["sequence"])
            launch = prepare_af2_refilter_launch(
                output_dir=dest, parent_pdb=pdb, target_chain=identity["target_chain"],
                binder_chain=identity["binder_chain"], gpu_id="0", python=paths.complexa_python,
                community_root=paths.community_models_root, af2_data_dir=paths.af2_data_dir,
                trex_repo_root=paths.repo_root, candidate_id=f"hotspot_calibration_{arm}_{index}",
                campaign_seed=0, config_delta={}, metric_reference_pdb=pdb)
            with (dest / "native.log").open("w") as log:
                subprocess.run(launch.argv, cwd=paths.repo_root, env=launch.environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True, timeout=900)
            raw = json.loads((dest / "af2_refilter_result.json").read_text())
            if raw["execution_input"]["input_sha256"] != file_sha256(pdb):
                raise ValueError(f"AF2 input differs from the published design: {arm} {index}")
            actual = verify_observation(raw, dest)
            write_json(dest / "measured.json", {"arm": arm, "index": index, "raw": actual,
                                                "axes": canonical_axes(actual)})
            print(json.dumps({"arm": arm, "index": index, "done": True}), flush=True)


def canonical_axes(actual):
    """verify_observation keys (plddt 0-1, i_pae, binder_scrmsd_ca) -> strict-criteria axes,
    the same conversion as trex/af2_observation.py:577-578."""
    return {"pLDDT": 100 * actual["plddt"], "iPAE": actual["i_pae"], "binder_scRMSD": actual["binder_scrmsd_ca"]}


def _bootstrap(values, rng):
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(BOOTSTRAP))
    return means[int(0.025 * BOOTSTRAP)], means[int(0.975 * BOOTSTRAP) - 1]


def _strict(axes):
    from trex.success_criteria import is_strict_success
    return is_strict_success(axes)


def analyze(args):
    rng = random.Random(0)
    report = {"targets": {}}
    for out in map(Path, args.out):
        config = json.loads((out / "calibration.json").read_text())
        arms = {}
        for arm in config["arms"]:
            rows = _design_rows(out / arm)
            af2_rows = {}
            for path in sorted((out / arm / "af2").glob("*/measured.json")):
                measured = json.loads(path.read_text())
                af2_rows[measured["index"]] = measured["axes"]
            coverage = [rows[i]["coverage"] for i in sorted(rows)]
            obedience = [rows[i]["obedience"] for i in sorted(rows) if rows[i]["obedience"] is not None]
            arms[arm] = {"rows": rows, "mean_coverage": sum(coverage) / len(coverage),
                         "coverage_ci95": _bootstrap(coverage, rng),
                         "mean_obedience_within_arm": (sum(obedience) / len(obedience)) if obedience else None,
                         "published": sum(r["published"] for r in rows.values()),
                         "af2_indices": sorted(af2_rows),
                         "af2_strict": sum(_strict(axes) for axes in af2_rows.values()),
                         "af2_median_iPAE": (sorted(a["iPAE"] for a in af2_rows.values())[len(af2_rows) // 2]
                                             if af2_rows else None)}
        rules = [a for a in arms if a != REFERENCE_ARM]
        if len(rules) < 2:
            raise ValueError(f"{out}: the decision rule compares at least two rule arms")
        paired = {}
        for a in rules:
            for b in rules:
                if a < b:
                    diffs = [arms[a]["rows"][i]["coverage"] - arms[b]["rows"][i]["coverage"]
                             for i in sorted(arms[a]["rows"])]
                    paired[f"{a}-{b}"] = {"mean": sum(diffs) / len(diffs), "ci95": _bootstrap(diffs, rng)}
        # How close each rule comes to upstream's own atoms (rule minus reference).
        versus_reference = {}
        if REFERENCE_ARM in arms:
            for a in rules:
                diffs = [arms[a]["rows"][i]["coverage"] - arms[REFERENCE_ARM]["rows"][i]["coverage"]
                         for i in sorted(arms[a]["rows"])]
                versus_reference[a] = {"mean": sum(diffs) / len(diffs), "ci95": _bootstrap(diffs, rng)}
        report["targets"][str(out)] = {
            "arms": {k: {key: v for key, v in a.items() if key != "rows"} for k, a in arms.items()},
            "paired_coverage_differences": paired,
            "coverage_minus_upstream_reference": versus_reference}
    # Decision rule (pre-registered: fixed before any data).
    decision = {"default": "exposed_sidechain", "basis": "no measurable difference (tie-break)"}
    targets = list(report["targets"].values())
    reference = [t["arms"][REFERENCE_ARM] for t in targets if REFERENCE_ARM in t["arms"]]
    if reference and reference[0]["mean_coverage"] < 0.5:
        decision = {"default": None, "basis": "sanity check failed: upstream_reference mean coverage < 0.5"}
    else:
        leaders = []
        for t in targets:
            rules = {k: v for k, v in t["arms"].items() if k != REFERENCE_ARM}
            ranked = sorted(rules, key=lambda k: rules[k]["mean_coverage"], reverse=True)
            leader, runner = ranked[0], ranked[1]
            if rules[leader]["mean_coverage"] == rules[runner]["mean_coverage"]:
                leaders.append((None, False))  # exact tie at the top: no leader on this target
                continue
            key = "-".join(sorted((leader, runner)))
            lo, hi = t["paired_coverage_differences"][key]["ci95"]
            leaders.append((leader, not (lo <= 0.0 <= hi)))
        if len({l for l, _ in leaders}) == 1 and leaders[0][0] and any(excludes for _, excludes in leaders):
            decision = {"default": leaders[0][0], "basis": "highest coverage on every target; paired CI excludes 0"}
        chosen = decision["default"]
        if chosen:
            fewer_everywhere = all(
                all(t["arms"][chosen]["af2_strict"] < t["arms"][o]["af2_strict"]
                    for o in t["arms"] if o not in (chosen, REFERENCE_ARM))
                for t in targets)
            if fewer_everywhere:
                decision = {"default": None, "basis": f"AF2 guard: {chosen} has the fewest strict passes on every "
                                                       "target; return to the user"}
    report["decision"] = decision
    text = json.dumps(report, indent=2, default=list)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--target-pdb", required=True)
    g.add_argument("--chains", required=True)
    g.add_argument("--hotspot", action="append", required=True)
    g.add_argument("--length", type=int, nargs=2, required=True)
    g.add_argument("--designs", type=int, required=True)
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--runtime", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--arm", action="append", choices=("exposed_sidechain", "terminal_sidechain", "whole_residue"),
                   required=True)
    g.add_argument("--reference", help="Upstream reference atoms, e.g. 'A56:CG,OH;A115:CG,SD'")
    a = sub.add_parser("af2")
    a.add_argument("--out", required=True)
    a.add_argument("--indices", default="0-15")
    z = sub.add_parser("analyze")
    z.add_argument("--out", action="append", required=True)
    z.add_argument("--report")
    args = parser.parse_args()
    {"generate": generate, "af2": af2, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
