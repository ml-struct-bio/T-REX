"""Native RFD4-Proteina binder generation -> integrity-checked diagnostic output.

Upstream references are to RosettaCommons/RFD4-Proteina at bc004fe6 (v0.0.3).
"""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
from trex.design_contracts import length_range
from trex.identity import exclusive_lock
from trex.methods.contracts import (complex_identity, inside, read_protein, residues, sha256,
                                    translate_hotspots, write_json)


SPEC_KEY = "binder"  # spec key -> example ids binder_0..binder_{N-1} (inference_utils/datasets.py:132)
_COLLECTION_LOCK = ".rfd4-collection.lock"
_last_target_cif = None  # One validated conversion per controller process.
_PARAMETERS = json.loads(Path(__file__).with_name("method.json").read_text())["parameters"]
OFFICIAL_BATCH = 8  # cookbook binder recipe num_replicates=8 batch_size=8 (docs/how-to/cookbook.md:62-63)
TRAINING_CROP_TOKENS = 384  # release fine-tune crop (configs/releases/flow/2026_10_19_hero_lora_c384.yaml:8)
MAX_TOKENS = 1024  # largest default compile_lengths bucket (configs/inference.yaml:51); longer inputs raise
                   # "exceeds the largest bucket" (src/rfproteina/datapipes/schema/base.py:378-391)
MAX_CA_GAP = 4.2  # consecutive CA-CA distance above this is a physical chain break
BACKBONE = frozenset({"N", "CA", "C", "O", "OXT"})
STANDARD = frozenset({"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"})
# Heavy-atom side-chain bonds of the standard residues, walked outward from CA. The PRO ring closure
# CD-N is left out so that bond distance counts along the side chain (CB 1, CG 2, CD 3).
SIDECHAIN_BONDS = {
    "ALA": ("CA-CB",),
    "ARG": ("CA-CB", "CB-CG", "CG-CD", "CD-NE", "NE-CZ", "CZ-NH1", "CZ-NH2"),
    "ASN": ("CA-CB", "CB-CG", "CG-OD1", "CG-ND2"),
    "ASP": ("CA-CB", "CB-CG", "CG-OD1", "CG-OD2"),
    "CYS": ("CA-CB", "CB-SG"),
    "GLN": ("CA-CB", "CB-CG", "CG-CD", "CD-OE1", "CD-NE2"),
    "GLU": ("CA-CB", "CB-CG", "CG-CD", "CD-OE1", "CD-OE2"),
    "GLY": (),
    "HIS": ("CA-CB", "CB-CG", "CG-ND1", "CG-CD2", "ND1-CE1", "CD2-NE2", "CE1-NE2"),
    "ILE": ("CA-CB", "CB-CG1", "CB-CG2", "CG1-CD1"),
    "LEU": ("CA-CB", "CB-CG", "CG-CD1", "CG-CD2"),
    "LYS": ("CA-CB", "CB-CG", "CG-CD", "CD-CE", "CE-NZ"),
    "MET": ("CA-CB", "CB-CG", "CG-SD", "SD-CE"),
    "PHE": ("CA-CB", "CB-CG", "CG-CD1", "CG-CD2", "CD1-CE1", "CD2-CE2", "CE1-CZ", "CE2-CZ"),
    "PRO": ("CA-CB", "CB-CG", "CG-CD"),
    "SER": ("CA-CB", "CB-OG"),
    "THR": ("CA-CB", "CB-OG1", "CB-CG2"),
    "TRP": ("CA-CB", "CB-CG", "CG-CD1", "CG-CD2", "CD1-NE1", "NE1-CE2", "CD2-CE2", "CD2-CE3",
            "CE2-CZ2", "CE3-CZ3", "CZ2-CH2", "CZ3-CH2"),
    "TYR": ("CA-CB", "CB-CG", "CG-CD1", "CG-CD2", "CD1-CE1", "CD2-CE2", "CE1-CZ", "CE2-CZ", "CZ-OH"),
    "VAL": ("CA-CB", "CB-CG1", "CB-CG2"),
}


def search_value(launch, name):
    from trex.methods.capability import normalize_category
    spec = _PARAMETERS[name]
    value = launch.get("search_parameters", {}).get(name, spec["default"])
    try:
        return normalize_category(value, spec["values"])
    except ValueError as exc:
        raise ValueError(f"Invalid RFD4-Proteina {name}: {value!r}") from exc


def recycle_schedule(base, nsteps):
    """Apportion native bands with exact step/pass totals and monotone depths.

    Minimize squared band-width error within the smallest integer neighborhood
    of proportional widths that permits both totals. Ties follow native band order.
    The original step count returns the native bands byte-for-byte as values.
    """
    from fractions import Fraction
    base = tuple((int(width), int(depth)) for width, depth in base)
    if not base or any(w <= 0 or d <= 0 for w, d in base):
        raise ValueError("Invalid native recycling bands")
    total = sum(w for w, _ in base)
    passes = Fraction(sum(w*d for w, d in base) * nsteps, total)
    if passes.denominator != 1:
        raise ValueError("Step count cannot preserve the native mean trunk-pass count")
    if nsteps == total:
        return [list(band) for band in base]
    target = int(passes)
    for radius in range(nsteps + 1):
        states = {(0, 0): (0, ())}
        for width, depth in base:
            floor = width*nsteps // total
            ceil = (width*nsteps + total-1) // total
            updated = {}
            for (used, work), (cost, widths) in states.items():
                for assigned in range(max(0, floor-radius), min(nsteps-used, ceil+radius)+1):
                    key = used+assigned, work+assigned*depth
                    if key[1] > target:
                        continue
                    value = cost+(assigned*total-width*nsteps)**2, widths+(assigned,)
                    if key not in updated or value < updated[key]:
                        updated[key] = value
            states = updated
        if (nsteps, target) in states:
            widths = states[nsteps, target][1]
            return [[w, d] for w, (_, d) in zip(widths, base) if w]
    raise ValueError("Native recycle bands cannot match requested steps and trunk passes")


def sampling_settings(launch):
    import yaml
    preset = search_value(launch, "recycle_preset")
    shape = search_value(launch, "recycle_shape")
    nsteps = search_value(launch, "nsteps")
    source = Path(launch["runtime"]["repo"]) / "configs/recycle_strategy" / preset / (shape+".yaml")
    baseline = yaml.safe_load(source.read_text())["n_recycle_schedule"]
    schedule = recycle_schedule(baseline, nsteps)
    return {
        "nsteps": nsteps, "recycle_preset": preset, "recycle_shape": shape,
        "backbone_tsr_k": search_value(launch, "backbone_tsr_k"),
        "latent_tsr_k": search_value(launch, "latent_tsr_k"),
        "n_recycle_schedule": schedule,
        "trunk_passes_per_design": sum(w*d for w, d in schedule),
        "preset_file_sha256": sha256(source),
        "refined_tail_intervals": 20,
        "search_mode": "vanilla",
    }


def _entries(target):
    return target.get("chains", [target])


def _heavy(residue):
    return [atom for atom in residue if atom.element not in {"H", "D"}]


def _bond_distance_from_ca(resname):
    """Shortest bond-path distance from CA for each side-chain atom of a standard residue."""
    graph = {}
    for bond in SIDECHAIN_BONDS[resname]:
        a, b = bond.split("-")
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    distance, queue = {"CA": 0}, ["CA"]
    while queue:
        atom = queue.pop(0)
        for other in sorted(graph.get(atom, ())):
            if other not in distance:
                distance[other] = distance[atom] + 1
                queue.append(other)
    return {atom: d for atom, d in distance.items() if atom not in BACKBONE}


def _sasa(model, chains):
    """Per-atom SASA of the unbound target: selected chains, standard residues, heavy atoms."""
    from Bio.PDB import Structure, Model, Chain
    from Bio.PDB.SASA import ShrakeRupley
    structure = Structure.Structure("target")
    copy = Model.Model(0)
    structure.add(copy)
    for name in chains:
        chain = Chain.Chain(name)
        copy.add(chain)
        for residue, _ in residues(model[name]):
            new = residue.copy()
            for atom in list(new):
                if atom.element in {"H", "D"}:
                    new.detach_child(atom.id)
            chain.add(new)
    ShrakeRupley().compute(copy, level="A")
    return {(chain.id, residue.id[1], atom.get_id()): atom.sasa
            for chain in copy for residue in chain for atom in residue}


def hotspot_atoms(model, target, hotspots_author, rule):
    """Map residue-level author hotspots to RFD4 C_HOT atom selections (atoms present only).

    Training samples hotspots only from target atoms with real coordinates
    (transforms/utils/ppi_utils.py:40-42), so atoms upstream would fill in are never chosen.
    """
    if rule not in _PARAMETERS["hotspot_atoms"]["values"]:
        raise ValueError(f"Unreviewed RFD4-Proteina hotspot_atoms: {rule!r}")
    entries = {entry["chain"]: entry for entry in _entries(target)}
    sasa = _sasa(model, list(entries)) if rule == "exposed_sidechain" and hotspots_author else {}
    chosen, truncated = [], []
    for token in hotspots_author:
        match = re.fullmatch(r"([A-Za-z0-9])([1-9][0-9]*)", token)
        if not match or match[1] not in entries:
            raise ValueError(f"Unmapped author-chain hotspot: {token}")
        chain, number = match[1], int(match[2])
        entry = entries[chain]
        if number not in entry["residue_numbers"]:
            raise ValueError(f"Hotspot absent from input: {token}")
        residue = model[chain][(" ", number, " ")]
        resname = residue.get_resname()
        present = {atom.get_id() for atom in _heavy(residue)}
        expected = set(_bond_distance_from_ca(resname))
        side = sorted(present & expected)
        if expected - present:
            truncated.append(token)
        if rule == "whole_residue":
            names = sorted(present - {"OXT"})
        elif not side:
            names = ["CA"]  # Gly, or a residue truncated to its backbone
        elif rule == "exposed_sidechain":
            best = max(sasa[(chain, number, name)] for name in side)
            names = [min(name for name in side if sasa[(chain, number, name)] == best)]
        else:
            distance = _bond_distance_from_ca(resname)
            far = max(distance[name] for name in side)
            names = sorted(name for name in side if distance[name] == far)
        label = entry["residue_numbers"].index(number) + 1
        chosen.append({"author": token, "chain": chain, "label_seq_id": label, "res_name": resname,
                       "atoms": names})
    return chosen, truncated


def _check_target(root, launch):
    target = launch["target"]
    entries = _entries(target)
    for entry in entries:
        numbers = entry["residue_numbers"]
        if (not numbers or numbers != list(range(numbers[0], numbers[-1] + 1))
                or len(numbers) != len(entry["sequence"])):
            raise ValueError(f"RFD4-Proteina requires a complete contiguous map within chain {entry['chain']}")
    if translate_hotspots(launch["hotspots_author"], target) != launch["hotspots_sequence"]:
        raise ValueError("RFD4-Proteina hotspot mapping differs from target sequence")
    model = read_protein(inside(root, target["file"]))
    if [c.id for c in model if residues(c)] != [e["chain"] for e in entries]:
        raise ValueError("RFD4-Proteina input file contains unselected or reordered target chains")
    import numpy as np
    for entry in entries:
        rows = residues(model[entry["chain"]])
        for residue, _ in rows:
            if residue.get_resname() not in STANDARD:
                raise ValueError(f"Non-standard target residue {entry['chain']}{residue.id[1]} "
                                 f"{residue.get_resname()}")
        coords = np.asarray([residue["CA"].coord for residue, _ in rows])
        gaps = np.linalg.norm(coords[1:] - coords[:-1], axis=1)
        for index in np.flatnonzero(gaps > MAX_CA_GAP):
            raise ValueError(f"Chain break in target chain {entry['chain']} between residues "
                             f"{rows[index][0].id[1]} and {rows[index + 1][0].id[1]} "
                             f"(CA-CA {gaps[index]:.2f} A)")
    return model


def _incomplete_residues(model, target):
    out = []
    for entry in _entries(target):
        for residue, _ in residues(model[entry["chain"]]):
            expected = set(_bond_distance_from_ca(residue.get_resname()))
            if expected - {atom.get_id() for atom in _heavy(residue)}:
                out.append(f"{entry['chain']}{residue.id[1]}")
    return out


def total_tokens(launch):
    _, hi = length_range(launch["length_range"])
    return sum(len(entry["sequence"]) for entry in _entries(launch["target"])) + hi


def _write_target_cif(root, launch, entries, cif):
    global _last_target_cif
    source = inside(root, launch["target"]["file"])
    helper = Path(__file__).with_name("write_target_cif.py")
    runtime = launch["runtime"]
    environment = launch.get("protocol", {}).get("environment_sha256")
    chains = tuple((e["chain"], len(e["sequence"])) for e in entries)
    source_hash = sha256(source)
    key = (source_hash, source.suffix, chains, runtime["python"], runtime.get("revision"),
           environment, sha256(helper))
    cached = _last_target_cif
    if environment and cached is not None and cached[0] == key:
        cif.write_bytes(cached[1])
        return
    result = subprocess.run([runtime["python"], "-I", str(helper), str(source), str(cif),
                             ",".join(chain for chain, _ in chains)], capture_output=True, text=True)
    if result.returncode:
        raise ValueError("RFD4-Proteina target conversion failed: " + result.stderr[-2000:])
    written = json.loads(result.stdout.strip().splitlines()[-1])
    if written["residues"] != dict(chains):
        raise ValueError("Converted target residue count differs from the target map")
    if environment:
        if sha256(source) != source_hash:
            raise ValueError("Target changed during RFD4-Proteina conversion")
        _last_target_cif = (key, cif.read_bytes())


def prepare(root, launch):
    root = Path(root)
    lo, hi = length_range(launch["length_range"])
    model = _check_target(root, launch)
    tokens = total_tokens(launch)
    if tokens > MAX_TOKENS:
        raise ValueError(f"Target plus longest binder is {tokens} tokens; RFD4-Proteina's largest "
                         f"compiled length is {MAX_TOKENS}")
    rule = search_value(launch, "hotspot_atoms")
    sampling_settings(launch)
    target = launch["target"]
    entries = _entries(target)
    chosen, truncated = hotspot_atoms(model, target, launch["hotspots_author"], rule)
    cif = root / "rfd4_target.cif"
    _write_target_cif(root, launch, entries, cif)
    segments = [f"{e['chain']}1-{len(e['sequence'])}" for e in entries]
    conditions = {
        # Upstream PPI recipe: one coordinate group for the whole target backbone, free pose
        # (docs/how-to/input_prep/yaml-json.md:220-224), target sequence known.
        "C_CRDGRP": {"1": [{"select": f"sel('{e['chain']}/*/*/[N,CA,C,O]')"} for e in entries]},
        "C_SEQ": {"true": [{"select": f"sel('{e['chain']}')"} for e in entries]},
    }
    if chosen:
        conditions["C_HOT"] = {"true": [
            {"select": f"sel('{h['chain']}/*/{h['label_seq_id']}/[{','.join(h['atoms'])}]')"}
            for h in chosen]}
    spec = {SPEC_KEY: {"input": str(cif.resolve()),
                       "contig": f"{lo}-{hi}, /0, " + ", /0, ".join(segments),
                       "conditions": conditions}}
    path = root / "rfd4_input.json"
    write_json(path, spec)
    hotspots = root / "rfd4_hotspots.json"
    write_json(hotspots, {"rule": rule, "selections": chosen,
                          "hotspot_from_truncated_residue": truncated,
                          "target_incomplete_residues": _incomplete_residues(model, target),
                          "total_tokens": tokens,
                          "beyond_training_crop": tokens > TRAINING_CROP_TOKENS})
    sampling = root / "rfd4_sampling.json"
    write_json(sampling, sampling_settings(launch))
    return {p.name: sha256(p) for p in (cif, path, hotspots, sampling)}


def batch_size(count, tokens):
    """Largest batch <= the token-dependent cap that divides ``count`` exactly.

    Conservative cap, pending a GPU memory measurement: the upstream recipe batch 8 up to the
    384-token training crop, batch 1 above.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"Invalid RFD4-Proteina design count {count!r}")
    cap = OFFICIAL_BATCH if tokens <= TRAINING_CROP_TOKENS else 1
    return max(b for b in range(1, cap + 1) if count % b == 0)


def rfd4_argv(root, launch):
    root = Path(root)
    runtime = launch["runtime"]
    seed = launch["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Invalid RFD4-Proteina seed {seed!r}")
    count = launch["count"]
    sampling = sampling_settings(launch)
    return [str(Path(runtime["python"]).parent / "rfd4-generate"),
            f"inputs={root / 'rfd4_input.json'}", f"out_dir={root / 'native'}",
            f"hf_ckpt_path={runtime['model_bundle']}", "hf_ckpt_revision=null",
            f"recycle_strategy={sampling['recycle_preset']}/{sampling['recycle_shape']}",
            f"generation.args.nsteps={sampling['nsteps']}",
            "generation.n_recycle_schedule=" + json.dumps(sampling["n_recycle_schedule"], separators=(",", ":")),
            f"generation.model.bb_ca.simulation_step_params.tsr_k={sampling['backbone_tsr_k']}",
            f"generation.model.local_latents.simulation_step_params.tsr_k={sampling['latent_tsr_k']}",
            f"num_replicates={count}", f"batch_size={batch_size(count, total_tokens(launch))}",
            f"seed={seed}", "prevalidate_inputs=true", "skip_existing=false",
            "~metrics", "compress_outputs=false", f"hydra.run.dir={root / 'hydra'}"]


def design_files(root, count):
    """{index: generated CIF} from upstream names, never from list position."""
    samples = Path(root) / "native" / "inference_samples"
    found = {}
    if not samples.is_dir():
        return found
    for folder in sorted(p for p in samples.iterdir() if p.is_dir()):
        match = re.fullmatch(SPEC_KEY + r"_(0|[1-9][0-9]*)", folder.name)
        if not match:
            raise ValueError(f"Unexpected RFD4-Proteina design folder: {folder.name}")
        index = int(match[1])
        if index >= count:
            raise ValueError(f"RFD4-Proteina output index outside the launch: {folder.name}")
        path = folder / f"{folder.name}_generated.cif"
        if path.is_file():
            found[index] = path
    return found


def _superpose(mobile, fixed):
    """Rotation and translation that best map ``mobile`` onto ``fixed`` (Kabsch)."""
    import numpy as np
    mobile_center, fixed_center = mobile.mean(0), fixed.mean(0)
    u, _, vh = np.linalg.svd((mobile - mobile_center).T @ (fixed - fixed_center))
    reflection = np.eye(3)
    reflection[-1, -1] = np.sign(np.linalg.det(u @ vh))
    rotation = u @ reflection @ vh
    return rotation, fixed_center - mobile_center @ rotation


def frame_on_target(generated_path, target_path, target, identity, out):
    """Rigidly move the whole generated complex into the input target frame; replace no atom.

    Target chains are paired by chain ID (a preserved contig segment keeps its input chain ID,
    upstream docs/reference/yaml-json.md contig table), never by sequence order, so identical
    copies of a homo-oligomer cannot be swapped. The framed model lists the target chains in
    input order, then the binder.
    """
    import numpy as np
    from Bio.PDB import Model, NeighborSearch, Structure
    from Bio.PDB.mmcifio import MMCIFIO
    generated, original = read_protein(generated_path), read_protein(target_path)
    chains = [e["chain"] for e in _entries(target)]
    binder_chain = identity["binder_chain"]
    if binder_chain in chains or sorted(identity["target_chain"].split(",")) != sorted(chains):
        raise ValueError("Generated target chain IDs differ from the input target chains")
    for entry in _entries(target):
        if "".join(aa for _, aa in residues(generated[entry["chain"]])) != entry["sequence"]:
            raise ValueError(f"Generated chain {entry['chain']} differs from the input target sequence")
    mobile = np.asarray([r["CA"].coord for c in chains for r, _ in residues(generated[c])], float)
    fixed = np.asarray([r["CA"].coord for c in chains for r, _ in residues(original[c])], float)
    if mobile.shape != fixed.shape:
        raise ValueError("Generated target residue count differs from the input target")
    rotation, translation = _superpose(mobile, fixed)
    for atom in generated.get_atoms():
        atom.set_coord(atom.coord @ rotation + translation)
    deviation = np.linalg.norm(mobile @ rotation + translation - fixed, axis=1)
    metrics = {"target_backbone_ca_rmsd_angstrom": float(np.sqrt(np.mean(deviation ** 2))),
               "target_backbone_ca_max_displacement_angstrom": float(deviation.max())}
    binder_atoms = [a for a in generated[binder_chain].get_atoms() if a.element not in {"H", "D"}]
    search = NeighborSearch(binder_atoms)
    squared = []
    for chain in chains:
        for (moved, _), (source, _) in zip(residues(generated[chain]), residues(original[chain])):
            side = {a.get_id(): a for a in _heavy(moved) if a.get_id() not in BACKBONE}
            if not any(search.search(a.coord, 8.0) for a in side.values()):
                continue
            for atom in _heavy(source):
                if atom.get_id() in side:
                    squared.append(float(np.sum((side[atom.get_id()].coord - atom.coord) ** 2)))
    if squared:
        metrics["target_interface_sidechain_rmsd_angstrom"] = float(np.sqrt(np.mean(squared)))
    structure = Structure.Structure("framed")
    model = Model.Model(0)
    structure.add(model)
    for name in chains + [binder_chain]:
        chain = generated[name]
        generated.detach_child(name)
        model.add(chain)
    for atom in structure.get_atoms():  # upstream leaves designed-atom B-factors NaN
        if not np.isfinite(atom.get_bfactor()):
            atom.set_bfactor(0.0)
    temp = Path(out).with_name(f"{Path(out).name}.{os.getpid()}.tmp")
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(temp))
    os.replace(temp, out)  # a concurrent collector never reads a half-written framed file
    return metrics


def collect(root, launch):
    """Publish designs only after rfd4-generate exited successfully: upstream writes CIFs in
    place, so a file seen during the run, or left by a failed or killed run, may be incomplete."""
    root = Path(root)
    terminal = root / "native_terminal.json"
    if not terminal.is_file() or json.loads(terminal.read_text()).get("returncode") != 0:
        return
    # A live worker publishes the batch. Recover unfinished outputs if it exited.
    with (root / _COLLECTION_LOCK).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        _collect(root, launch)


def _collect(root, launch):
    from Bio.PDB.PDBExceptions import PDBConstructionException
    from trex.methods.worker import publish
    target = launch["target"]
    lo, hi = launch["length_range"]
    extra_common = json.loads((root / "rfd4_hotspots.json").read_text())
    found = design_files(root, launch["count"])
    rejected = []
    for index in range(launch["count"]):
        if (root / f"completed_{index:04d}.json").exists():
            continue
        source = found.get(index)
        if source is None:
            rejected.append({"index": index, "reason": "no generated structure"})
            continue
        try:
            identity = complex_identity(source, target["sequence"])
            binder = identity["binder_sequence"]
            if not lo <= len(binder) <= hi:
                raise ValueError(f"Generated binder length {len(binder)} outside [{lo}, {hi}]")
            framed = root / f"framed_{index}.cif"
            if (root / f"completed_{index:04d}.json").exists():
                continue  # published by the other collector meanwhile; do not rewrite its file
            metrics = frame_on_target(source, inside(root, target["file"]), target, identity, framed)
            files = [source]
            native_input = source.with_name(f"{SPEC_KEY}_{index}_input.cif")
            if native_input.is_file():
                files.append(native_input)
            publish(root, launch, index, binder, framed, metrics, {
                "native_metric_scope": "post_generation_geometry", "sequence_design_completed": True,
                "sequence_source": "rfd4_proteina_codesign", "sidechain_packing_status": "native_all_atom",
                "target_output": "generated_complex_rigidly_framed_on_input_target",
                "native_binder_chain": identity["binder_chain"],
                # One upstream seed covers all replicates (rfproteina/generate.py:633-642); the
                # assessment's per-index seed is T-REX bookkeeping only.
                "native_seed": launch["seed"],
                "hotspot_atoms": extra_common,
                "sampling": json.loads((root / "rfd4_sampling.json").read_text()),
                "downstream_assessments_pending": ["canonical_AF2"]}, files)
        except (OSError, ValueError, KeyError, TypeError, PDBConstructionException) as exc:
            rejected.append({"index": index, "reason": f"{type(exc).__name__}: {exc}"})
    if rejected:
        write_json(root / "rejected_outputs.json", rejected)


def run(root, launch):
    root = Path(root)
    runtime = launch["runtime"]
    argv = rfd4_argv(root, launch)
    write_json(root / "native_running.json", {"command": argv, "seed": launch["seed"],
                                               "sampling": sampling_settings(launch)})
    log_path = root / "native_pipeline.log"
    # The worker's PYTHONPATH carries T-REX and the plugin; upstream runs exactly as installed.
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    with log_path.open("w") as log:
        result = subprocess.run(argv, cwd=runtime["repo"], env=env, stdout=log, stderr=subprocess.STDOUT)
    with exclusive_lock(root / _COLLECTION_LOCK):
        write_json(root / "native_terminal.json", {"returncode": result.returncode,
                                                    "log_sha256": sha256(log_path)})
        if result.returncode:
            tail = log_path.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"rfd4-generate exited {result.returncode}; nothing published: {tail}")
        _collect(root, launch)
    if not list(root.glob("completed_*.json")):
        rejected = root / "rejected_outputs.json"
        detail = rejected.read_text()[-1500:] if rejected.exists() else "no generated structure"
        raise RuntimeError("RFD4-Proteina returned no valid binder: " + detail)
