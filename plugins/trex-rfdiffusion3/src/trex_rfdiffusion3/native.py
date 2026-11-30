"""Native generation -> binder-only MPNN -> integrity-checked diagnostic output."""
from __future__ import annotations
import gzip
import json
from pathlib import Path
import shutil
import subprocess
from trex.design_contracts import length_range, validate_submission_chains
from trex.methods.contracts import (canonical_pdb, complex_identity, inside, read_protein,
                                    residues, sha256, translate_hotspots, write_json)


# Binder baseline is from the pinned Foundry example. Nearby variants change
# one axis only; they are exploratory, not validated improvements.
SAMPLER_PRESETS = {
    "binder_recommended": (3.0, 0.2),
    "step_2p5": (2.5, 0.2),
    "step_3p5": (3.5, 0.2),
    "gamma_0p1": (3.0, 0.1),
    "gamma_0p3": (3.0, 0.3),
}


def sampler_values(launch):
    preset = launch.get("search_parameters", {}).get("sampler_preset", "binder_recommended")
    try:
        return SAMPLER_PRESETS[preset]
    except KeyError as exc:
        raise ValueError(f"Unreviewed RFdiffusion3 sampler preset: {preset!r}") from exc


def prepare(root, launch):
    target = launch["target"]
    lo, hi = length_range(launch["length_range"])
    entries = target.get("chains", [target])
    for entry in entries:
        numbers = entry["residue_numbers"]
        if (not numbers or numbers != list(range(numbers[0], numbers[-1] + 1))
                or len(numbers) != len(entry["sequence"])):
            raise ValueError("RFD3 requires a complete contiguous map within each physical chain")
    if translate_hotspots(launch["hotspots_author"], target) != launch["hotspots_sequence"]:
        raise ValueError("RFD3 hotspot mapping differs from target sequence")
    # Do not include unselected chains/ligands accidentally through 'input'.
    model = read_protein(inside(root, target["file"]))
    if [c.id for c in model if residues(c)] != [e["chain"] for e in entries]:
        raise ValueError("RFD3 input file contains unselected or reordered target chains")
    selections = [f'{e["chain"]}{e["residue_numbers"][0]}-{e["residue_numbers"][-1]}' for e in entries]
    spec = {"input": str(inside(root, target["file"])),
            "contig": f"{lo}-{hi},/0," + ",/0,".join(selections),
            "select_fixed_atoms": {selection: "ALL" for selection in selections},
            "is_non_loopy": True, "infer_ori_strategy": "com"}
    if launch["hotspots_author"]:
        spec.update(select_hotspots={h: "ALL" for h in launch["hotspots_author"]},
                    infer_ori_strategy="hotspots")
    path = root / "rfd3_input.json"
    write_json(path, {"binder": spec})
    return {path.name: sha256(path)}


OFFICIAL_DIFFUSION_BATCH = 8  # Foundry models/rfd3/configs/inference_engine/rfdiffusion3.yaml:20-21 (8 x 1)


def batching(count):
    """(diffusion_batch_size, n_batches) for exactly ``count`` designs.

    The official default 8 designs runs as 8 x 1. Other counts use the largest
    diffusion batch <= 8 that divides the count, so the design count stays exact."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"Invalid RFdiffusion3 design count {count!r}")
    batch = max(b for b in range(1, OFFICIAL_DIFFUSION_BATCH + 1) if count % b == 0)
    return batch, count // batch


def rfd3_argv(root, launch):
    runtime = launch["runtime"]
    batch, n_batches = batching(launch["count"])
    step_scale, gamma_0 = sampler_values(launch)
    return [runtime["python"], "-m", "rfd3.cli", "design",
            f"inputs={root / 'rfd3_input.json'}", f"out_dir={root / 'native'}",
            f"ckpt_path={runtime['checkpoint']}", "prevalidate_inputs=True",
            "skip_existing=False", f"diffusion_batch_size={batch}",
            f"n_batches={n_batches}", f"seed={launch['seed']}",
            f"inference_sampler.step_scale={step_scale:g}",
            f"inference_sampler.gamma_0={gamma_0:g}"]


def check_fixed_target(source, target_file, target_sequence):
    """Match exact sequence and bound native fixed-target drift (rigid transforms OK)."""
    import numpy as np
    identity = complex_identity(source, target_sequence)
    before = read_protein(target_file)
    sequences = target_sequence.split("|")
    candidates = [c for c in before if residues(c)]
    if [''.join(aa for _, aa in residues(c)) for c in candidates] != sequences:
        raise ValueError("Source target chain order or sequence differs")
    after = read_protein(source)
    x = np.asarray([r["CA"].coord for c in candidates for r, _ in residues(c)])
    y = np.asarray([r["CA"].coord for c in identity["target_chain"].split(",") for r, _ in residues(after[c])])
    # RFD3's final coordinates can move a fixed motif slightly after denoising.
    # Compare after optimal rigid alignment; reject changes larger than sub-Angstrom
    # native-coordinate jitter and expose the observed drift as evidence.
    x_centered, y_centered = x - x.mean(0), y - y.mean(0)
    u, _, vh = np.linalg.svd(y_centered.T @ x_centered)
    reflection = np.eye(3)
    reflection[-1, -1] = np.linalg.det(u @ vh)
    aligned = y_centered @ u @ reflection @ vh + x.mean(0)
    deviations = np.linalg.norm(aligned - x, axis=1)
    rmsd = float(np.sqrt(np.mean(deviations ** 2)))
    max_deviation = float(np.max(deviations))
    if not np.isfinite(rmsd) or rmsd > .25 or max_deviation > .5:
        raise ValueError("RFdiffusion3 changed the fixed full-target backbone geometry")
    identity["fixed_target_ca_rmsd_angstrom"] = rmsd
    identity["fixed_target_ca_max_displacement_angstrom"] = max_deviation
    return identity


def mpnn_sequence(path, target, length):
    from Bio import SeqIO
    rows = list(SeqIO.parse(path, "fasta"))
    designs = [r for r in rows if "sample=" in r.description]
    if len(designs) != 1:
        raise ValueError("Expected exactly one MPNN sampled sequence, not its input/reference row")
    parts = str(designs[0].seq).split("/")
    # Official pdb_path_chains=B output may include only the designed chain.
    if len(parts) == 1:
        binder = parts[0]
    elif parts[:-1] == target.split("|"):
        binder = parts[-1]
    else:
        raise ValueError("MPNN sequence output has unexpected target/binder chains")
    validate_submission_chains({"B": binder})
    if len(binder) != length:
        raise ValueError("MPNN changed binder length")
    return binder


def replace_binder_sequence(path, out, sequence, binder_chain="B"):
    """Retain backbone only after sequence redesign; never retain stale sidechains."""
    from Bio.PDB import PDBIO
    from Bio.SeqUtils import seq3
    model = read_protein(path)
    rows = residues(model[binder_chain])
    if len(rows) != len(sequence):
        raise ValueError("Binder residue/sequence length mismatch")
    for (residue, _), aa in zip(rows, sequence):
        residue.resname = seq3(aa).upper()
        for atom in list(residue):
            if atom.name not in {"N", "CA", "C", "O"}:
                residue.detach_child(atom.id)
    io = PDBIO(); io.set_structure(model); io.save(str(out))


def run(root, launch):
    runtime = launch["runtime"]
    subprocess.run(rfd3_argv(root, launch), cwd=runtime["repo"], check=True)
    outputs = sorted((root / "native").glob("*.cif.gz"))
    if len(outputs) != launch["count"]:
        raise ValueError("RFdiffusion3 output count differs from requested completed backbones")
    from trex.methods.worker import publish
    for index, compressed in enumerate(outputs):
        source = root / f"native_{index}.cif"
        with gzip.open(compressed, "rb") as src, source.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        score_path = compressed.with_suffix("").with_suffix(".json")
        score = json.loads(score_path.read_text())
        identity = check_fixed_target(source, inside(root, launch["target"]["file"]), launch["target"]["sequence"])
        lo, hi = launch["length_range"]
        if not lo <= len(identity["binder_sequence"]) <= hi:
            raise ValueError("Generated binder outside requested range")
        canonical = root / f"backbone_{index}.pdb"
        canonical_pdb(source, canonical, launch["target"], identity["binder_sequence"])
        mpnn_dir = root / f"mpnn_{index}"
        mpnn = Path(runtime["mpnn_repo"])
        binder_chain = chr(65 + len(launch["target"]["sequence"].split("|")))
        argv = [runtime["python"], str(mpnn / "protein_mpnn_run.py"),
                "--pdb_path", str(canonical), "--pdb_path_chains", binder_chain, "--out_folder", str(mpnn_dir),
                "--num_seq_per_target", "1", "--batch_size", "1", "--sampling_temp", "0.1",
                "--seed", str(launch["seed"] + index), "--model_name", "v_48_020",
                "--backbone_noise", "0", "--path_to_model_weights", str(mpnn / "vanilla_model_weights")]
        subprocess.run(argv, cwd=mpnn, check=True)
        fasta = mpnn_dir / "seqs" / (canonical.stem + ".fa")
        binder = mpnn_sequence(fasta, launch["target"]["sequence"], len(identity["binder_sequence"]))
        redesigned = root / f"redesigned_{index}.pdb"
        replace_binder_sequence(canonical, redesigned, binder, binder_chain)
        complex_identity(redesigned, launch["target"]["sequence"], binder)
        metrics = {k: score["metrics"][k] for k in ("n_chainbreaks", "max_ca_deviation")}
        metrics.update({k: identity[k] for k in (
            "fixed_target_ca_rmsd_angstrom", "fixed_target_ca_max_displacement_angstrom")})
        publish(root, launch, index, binder, redesigned, metrics,
                {"native_metric_scope": "pre_MPNN_backbone_geometry", "sequence_design_completed": True,
                 "sidechain_packing_status": "binder_backbone_only_after_MPNN",
                 "downstream_assessments_pending": ["canonical_AF2"],
                 "native_diffused_index_map": score.get("diffused_index_map")},
                [compressed, source, score_path, canonical, fasta])
