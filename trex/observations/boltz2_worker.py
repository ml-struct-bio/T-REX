"""Execute the official CLI on frozen inputs; normalize outputs without rescoring."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from ..identity import atomic_json
from .backends import _sha
from .boltz2 import validate_runtime
from .structure import read_chains, sequence
from . import protocols


def predictor_arguments(launch):
    """One frozen protocol owns native settings; never duplicate YAML defaults."""
    pid = launch["protocol_id"]
    if protocols.spec_sha256(pid) != launch["protocol_spec_sha256"]:
        raise ValueError("Boltz-2 predictor protocol changed after admission")
    settings = protocols.spec(pid)["predictor"]
    if settings["diffusion_samples_per_seed"] != 1:
        raise ValueError("This version parses exactly one diffusion sample per seed")
    return ["--recycling_steps", str(settings["recycling_steps"]),
            "--sampling_steps", str(settings["sampling_steps"]),
            "--diffusion_samples", str(settings["diffusion_samples_per_seed"])]


def run(launch_path):
    launch_path = Path(launch_path).resolve()
    root = launch_path.parent
    launch = json.loads(launch_path.read_text())
    frozen = launch["frozen"]
    predictor_args = predictor_arguments(launch)
    runtime = validate_runtime(frozen["predictor_runtime"], frozen["sequence_input"])
    chains = frozen["sequence_input"]["chains"]
    source = root / "input.yaml"
    source.write_text(yaml.safe_dump({"version": 1, "sequences": [
        {"protein": {"id": label, "sequence": seq,
                     "msa": "empty" if label == frozen["binder_chain"] else runtime["target_msa"]}}
        for label, seq in chains]}, sort_keys=False))
    samples = []
    receipt = {"launch_sha256": _sha(launch_path), "samples": samples}
    for seed in frozen["sample_seeds"]:
        out = root / f"seed_{seed}"
        args = [runtime["python"], "-m", "boltz.main", "predict", str(source),
                "--out_dir", str(out), "--cache", runtime["cache"], "--checkpoint", runtime["checkpoint"],
                "--model", "boltz2", "--seed", str(seed), "--devices", "1", "--accelerator", "gpu",
                *predictor_args,
                "--write_full_pae", "--output_format", "pdb", "--num_workers", "0"]
        with (root / f"seed_{seed}.log").open("w") as log:
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
        predictions = list(out.rglob("input_model_0.pdb"))
        if len(predictions) != 1:
            raise ValueError("Expected exactly one official Boltz-2 prediction for this seed")
        pdb = predictions[0]
        actual = read_chains(pdb)
        if list(actual) != [label for label, _ in chains] or any(sequence(actual[c]) != seq for c, seq in chains):
            raise ValueError("Boltz-2 chain/sequence order differs from frozen confidence token order")
        with np.load(pdb.parent / "plddt_input_model_0.npz", allow_pickle=False) as v:
            plddt = v["plddt"]
        with np.load(pdb.parent / "pae_input_model_0.npz", allow_pickle=False) as v:
            pae = v["pae"]
        n = sum(len(seq) for _, seq in chains)
        if plddt.shape != (n,) or pae.shape != (n, n) or not np.isfinite(plddt).all() or not np.isfinite(pae).all():
            raise ValueError("Boltz-2 confidence shape or finiteness mismatch")
        if ((plddt < 0) | (plddt > 1)).any() or (pae < 0).any():
            raise ValueError("Boltz-2 confidence units mismatch")
        native = json.loads((pdb.parent / "confidence_input_model_0.json").read_text())
        pair = native.get("pair_chains_iptm")
        arrays = {"plddt_fraction": plddt, "pae": pae}
        if pair:
            arrays["pair_chains_iptm"] = np.asarray([[pair[str(i)][str(j)] for j in range(len(chains))] for i in range(len(chains))])
        confidence = root / f"confidence_{seed}.npz"
        np.savez_compressed(confidence, **arrays)
        assessment = root / f"assessment_{seed}.json"
        atomic_json(assessment, {"metrics": {"boltz2_iptm": native.get("iptm"), "boltz2_ptm": native.get("ptm")},
            "seed": seed, "predictor": "boltz2", "target_msa_sha256": runtime["target_msa_sha256"],
            "binder_msa": "single_sequence", "affinity": "not_requested", "native_confidence": native})
        paths = [pdb, confidence, assessment, source,
                 *[pdb.parent / name for name in ("plddt_input_model_0.npz", "pae_input_model_0.npz", "confidence_input_model_0.json")]]
        samples.append({"seed": seed, "model": "boltz2", "pdb": str(pdb.relative_to(root)),
                        "confidence": confidence.name, "assessment": assessment.name,
                        "files": {str(p.relative_to(root)): _sha(p) for p in paths}})
        atomic_json(root / "boltz2_completed.json", receipt)


if __name__ == "__main__":
    run(sys.argv[1])
