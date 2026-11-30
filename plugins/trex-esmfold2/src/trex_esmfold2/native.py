"""Native method implementation; imported only when executing or parsing."""
from __future__ import annotations
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from trex.methods.contracts import (
    FOLD_PROTOCOL, HERO_CRITICS, INVERSION_MODELS, SCALING_CRITICS, guideflip_validators,
    canonical_pdb, complex_identity, digest, finite_metrics, inside, sha256,
    validate_critics, write_json,
)
from trex.methods.geometry import pae_metrics, pose_agreement, verify_token_order
from trex.methods.worker import publish, _array, run_ipsae

def run_fold(root, launch):
    from esm.models.esmfold2 import EsmFold2Model, ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
    import numpy as np
    model_id = "biohub/ESMFold2" + ("-Fast" if launch["family"].endswith("fast") else "")
    model = EsmFold2Model.from_pretrained(model_id, device="cuda").eval()
    target, binder = launch["target"]["sequence"], launch["parent"]["binder_sequence"]
    output = ESMFold2InputBuilder().fold(
        model, StructurePredictionInput(sequences=[
            ProteinInput(id="A", sequence=target), ProteinInput(id="B", sequence=binder)]),
        **FOLD_PROTOCOL, seed=launch["seed"],
    )
    verify_token_order(output.complex, target, binder)
    if not 0 <= float(output.iptm) <= 1 or not 0 <= float(output.ptm) <= 1:
        raise ValueError("Invalid ESMFold2 TM confidence scale")
    cif = root / "prediction.cif"
    cif.write_text(output.complex.to_mmcif())
    complex_identity(cif, target, binder)
    # The two ProteinInput chains are unmodified amino-acid sequences: one token/residue.
    plddt, pae = _array(output.plddt), _array(output.pae)
    if plddt.shape != (len(target) + len(binder),) or not np.isfinite(plddt).all() or not ((0 <= plddt) & (plddt <= 1)).all():
        raise ValueError("Unexpected ESMFold2 pLDDT shape/units (expected residue fractions)")
    arrays = root / "confidence.npz"
    np.savez_compressed(arrays, pae=pae, plddt_fraction=plddt)
    pdb = root / "prediction.pdb"
    canonical_pdb(cif, pdb, launch["target"], binder)
    metrics = {"iptm": float(output.iptm), "ptm": float(output.ptm),
               "binder_plddt_fraction": float(plddt[len(target):].mean())}
    metrics.update(pae_metrics(pae, pdb, target, binder))
    metrics.update(pose_agreement(pdb, inside(root, launch["parent"]["file"]), target, binder))
    ipsae, status, files = run_ipsae(root, launch, pdb, pae, plddt, metrics["iptm"])
    metrics.update(ipsae)
    publish(root, launch, 0, binder, cif, metrics, {
        "diagnostic_status": status, "msa_mode": "query_only",
        "pae_contact_definition": "bidirectional_mean_CA_distance_le_8_angstrom",
        "pose_definition": "binder_CA_RMSD_after_all_target_CA_fit",
    }, [arrays, pdb, *files])



def _serializable(value):
    if isinstance(value, dict):
        return {str(k): _serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serializable(v) for v in value]
    if hasattr(value, "detach"):
        # Tensor.tolist supports bfloat16, which NumPy cannot represent natively.
        # This converts persisted values only; model computation is unchanged.
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value




def _critic_report(critic):
    row = {key: _serializable(value) for key, value in critic.items()
           if key != "complex"}
    # The pinned upstream deliberately returns NaN for this antibody-only score
    # on minibinders. Preserve its absence and reason; other nonfinite values
    # remain errors in the strict JSON/metric validation below.
    key = "cdr_distogram_iptm_proxy"
    value = row.get(key)
    if row.get("is_antibody") is False and isinstance(value, float) and math.isnan(value):
        row[key] = None
        row["metric_status"] = {key: {"status": "not_applicable",
                                      "reason": "non_antibody_binder",
                                      "upstream_value": "NaN"}}
    return row



def design_length(root, launch):
    """The exact length recorded at launch, else None (seeded choice from the length range)."""
    name = (launch.get("input_files") or {}).get("length_choice")
    if name is None:
        return None
    value = json.loads(inside(root, name).read_text())
    lower, upper = launch["length_range"]
    if (value.get("binder_length_choice") != "exact_request" or lower != upper
            or type(value.get("binder_length")) is not int or value["binder_length"] != lower):
        raise ValueError("ESMFold2-design exact length record differs from the launch length range")
    return lower



def configure_design_steps(module, launch):
    """The cookbook reads its module-global STEPS at each optimization iteration.

    Set this in the worker's private imported module; never modify upstream files.
    Both the loop and normalized temperature/LR schedule use the selected count.
    """
    from trex.methods.capability import normalize_category
    spec = json.loads(Path(__file__).with_name("esmfold2_design.json").read_text())["parameters"]["optimization_steps"]
    value = normalize_category(launch.get("search_parameters", {}).get("optimization_steps", spec["default"]),
                               spec["values"])
    if getattr(module, "STEPS", None) != spec["default"]:
        raise ValueError("ESMFold2 pinned optimization baseline changed")
    module.STEPS = value
    return value


def run_design(root, launch):
    from .adapter import HOTSPOT_POLICY, sequence_only_hotspots
    exact = design_length(root, launch)
    # Sequence-only conditioning cannot tell identical target copies apart, so a
    # hotspot pair spanning two of them is ill-posed. Structure-conditioned families
    # still receive the manifest's full hotspots_sequence; only this call is narrowed.
    hotspots, dropped_hotspots = sequence_only_hotspots(launch)
    default_source = Path(launch["runtime"]["repo"]) / "cookbook/tutorials/binder_design.py"
    source = Path(launch["runtime"].get("design_source_overlay", default_source))
    if "|" in launch["target"]["sequence"] and not launch["runtime"].get("design_source_overlay"):
        raise ValueError("Multichain design requires an explicitly hashed and qualified source overlay")
    spec = importlib.util.spec_from_file_location("trex_pinned_esm_design", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    optimization_steps = configure_design_steps(module, launch)
    design = module.ESMFold2Design()
    if tuple(design.inversion_model_names) != INVERSION_MODELS or tuple(design.hero_critic_hf_paths) != HERO_CRITICS:
        raise ValueError("Official ESMFold2 ensemble definition changed")
    design.load(use_scaling_critics=True)
    if tuple(design.scaling_critic_hf_paths) != SCALING_CRITICS:
        raise ValueError("Scaling ensemble was not loaded in full")
    for index in range(launch["count"]):
        seed = launch["seed"] + index
        # The one exact launch length; a launch without a recorded length draws a
        # seeded length from its range.
        length = exact if exact is not None else random.Random(seed).randint(*launch["length_range"])
        sequences, trajectory, critics = design.design(
            target_name="trex_official_target", binder_name="trex_de_novo_minibinder",
            target_sequence=launch["target"]["sequence"],
            binder_sequence=module.MUTABLE_TOKEN * length, is_antibody=False,
            seed=seed, batch_size=1, target_hotspot_ids=hotspots or None,
        )
        validate_critics(critics, sequences)
        target, binder = sequences[0].rsplit("|", 1)
        if target != launch["target"]["sequence"] or len(binder) != length:
            raise ValueError("Official design changed the target or requested binder length")
        files, critic_report = [], []
        for critic in critics:
            row = _critic_report(critic)
            if critic["complex"] is not None:
                path = root / f'{index}_{critic["critic_name"]}.cif'
                path.write_text(critic["complex"].to_mmcif_string())
                complex_identity(path, target, binder)
                files.append(path)
                row["complex_file"] = path.name
            critic_report.append(row)
        raw = root / f"critics_{index}.json"
        write_json(raw, critic_report)
        trajectory_path = root / f"trajectory_{index}.json"
        write_json(trajectory_path, _serializable(trajectory))
        # Fixed hero for canonical conversion. Retain all critics, do not pick the best score.
        selected = next(r for r in critics if r["critic_name"] == "ESMFold2-Experimental")
        cif = root / f'{index}_ESMFold2-Experimental.cif'
        extra = {"optimization_steps": optimization_steps, "inversion_models": list(INVERSION_MODELS), "hero_critics": list(HERO_CRITICS),
                 "scaling_critics": list(SCALING_CRITICS),
                 "canonical_pose_source": "ESMFold2-Experimental",
                 "conditioning": "full_target_sequence_and_sequence_mapped_hotspots",
                 "hotspot_conditioning": {
                     "policy": HOTSPOT_POLICY,
                     "requested": list(launch["hotspots_sequence"] or []),
                     "conditioned": list(hotspots),
                     "dropped_symmetry_degenerate": dropped_hotspots,
                     "reason": ("a sequence-only predictor may order interchangeable target copies "
                                "either way, so hotspots on two copies of one sequence are not one "
                                "epitope; structure-conditioned families keep the full set")}}
        if exact is not None:
            extra.update(binder_length_choice="exact_request", binder_length_requested=exact,
                         binder_length_actual=len(binder))
        publish(root, launch, index, binder, cif,
                {"hero_iptm": float(selected["iptm"]), "final_loss": float(selected["final_loss"]),
                 "completed_critics": len(critics)},
                extra, [*files, raw, trajectory_path])
