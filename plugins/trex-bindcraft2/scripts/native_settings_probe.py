"""Run in the BC2 environment on CPU: parse inputs/weights, never predict."""
import argparse
import json
import os
from pathlib import Path

# Bound JAX CPU initialization to two allowed cores, including on login nodes.
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

from bindcraft.settings import read_settings, load_settings, build_design_settings
from bindcraft import design_workers
from bindcraft.preflight import preflight_campaign
from bindcraft.protein_preparation import prepare_targets
from bindcraft.protein import AMINO_ACIDS, ResidueFlags
from bindcraft.model_weights import model_weights
import numpy as np
from unittest.mock import patch

parser = argparse.ArgumentParser()
parser.add_argument("settings", type=Path, nargs="+")
parser.add_argument("--report", type=Path, required=True)
args = parser.parse_args()
reports = []
parameters, mpnn = model_weights(download=False)
for settings_path in args.settings:
    manifest = json.loads((settings_path.parent / "trex_bindcraft2_launch.json").read_text())
    settings = read_settings(settings_path)
    required = preflight_campaign(settings, settings["project_folder"], parameters, mpnn)
    design_settings = build_design_settings(settings)
    targets = prepare_targets(design_settings)
    profile = manifest.get("target_profile")
    states = profile["states"] if profile else [{"name": "target", "target": manifest["target"],
                                                "hotspots": settings["targets"][0].get("hotspots", "").split(",")}]
    assert set(targets) == {s["name"] for s in states}
    prepared = []
    for state in states:
        protein = targets[state["name"]]
        sequence = "".join(AMINO_ACIDS[i] for i in np.asarray(protein.sequence).argmax(axis=-1))
        assert sequence == state["target"]["sequence"]
        flags = np.asarray(protein.flags)
        hotspot_mask = (flags & int(ResidueFlags.HOTSPOT)) != 0
        hotspot_count = int(np.count_nonzero(hotspot_mask))
        expected_hotspots = {int(token[1:]) for token in state["hotspots"] if token}
        actual_hotspots = {number for number, is_hot in zip(state["target"]["residue_numbers"], hotspot_mask) if is_hot}
        assert actual_hotspots == expected_hotspots
        prepared.append({"name": state["name"], "target_residues": len(sequence),
                         "hotspot_count": hotspot_count, "hotspot_author_numbers": sorted(actual_hotspots)})
    request = json.loads(settings_path.read_text())
    assert not manifest.get("explicit_action_overrides"), "Probe the default adapter, not a tuned action"
    inputs = {key: request[key] for key in (
        "modality", "targets", "binder_lengths", "campaign_seed", "project_folder")}
    reference = load_settings(inputs)
    differences = {key: {"native": reference.get(key), "adapter": settings.get(key)}
                   for key in set(reference) | set(settings)
                   if key != "save_design_trajectory" and reference.get(key) != settings.get(key)}
    assert not differences, differences
    assert settings["sequence_candidates"] == 10
    assert settings["enough_passing_sequences"] == 3
    assert settings["autotune"] is True and settings["desperation"] is True
    assert settings.get("compile_next_length", True) is True
    assert settings.get("auto_multi_gpu", True) is True
    assert "max_trajectories" not in settings
    # Exercise the real native allocation code with synthetic memory availability.
    # This checks settings translation; it does not claim a GPU execution pass.
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7"}),\
         patch.object(design_workers, "design_gpu_memory_gb", return_value={"7": (80, 80)}),\
         patch.object(design_workers, "available_host_memory_gb", return_value=64):
        plan = design_workers.plan_design_workers(settings, residue_count=256)
    assert len(plan) > 1 and {worker["gpu"] for worker in plan} == {"7"}
    reports.append({"mode": manifest["binding_site_mode"], "native_preflight": "passed",
                    "prepared_targets": prepared,
                    "required_checkpoints": list(required), "resolved_settings": settings,
                    "native_reference_settings": reference,
                    "scientific_setting_differences": differences,
                    "synthetic_native_worker_plan": plan,
                    "retention_only_override": {"save_design_trajectory": True},
                    "prediction_launched": False})
args.report.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n")
print(json.dumps([{"mode": r["mode"], "preflight": r["native_preflight"],
                   "prepared_targets": r["prepared_targets"]}
                  for r in reports]))
