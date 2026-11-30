"""No heavy model imports; source/assets/route qualification must pass first."""
from pathlib import Path
import re
import subprocess
from trex.methods.catalog import NativeMethod


def validate_assets(runtime):
    assets = runtime["assets"]
    checkpoint = Path(runtime["checkpoint"])
    mpnn = Path(runtime["mpnn_repo"])
    required = [checkpoint, mpnn / "protein_mpnn_run.py", mpnn / "protein_mpnn_utils.py",
                mpnn / "vanilla_model_weights/v_48_020.pt"]
    pinned_paths = {str(Path(path).resolve()) for path in assets}
    if any(not p.is_file() or str(p.resolve()) not in pinned_paths for p in required):
        raise ValueError("RFdiffusion3/ProteinMPNN source and checkpoints are not completely asset-pinned")
    expected = runtime.get("mpnn_revision", "")
    if not re.fullmatch(r"[a-f0-9]{40}", expected):
        raise ValueError("Pin an immutable ProteinMPNN source revision")
    revision = subprocess.check_output(["git", "-C", str(mpnn), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(mpnn), "diff", "HEAD", "--name-only"], text=True).strip()
    if revision != expected or dirty:
        raise ValueError("ProteinMPNN source changed")


def validate_environment(runtime):
    result = subprocess.run([runtime["python"], "-I", "-c",
        "import rfd3, foundry, torch, Bio; print(rfd3.__file__)"],
        capture_output=True, text=True, timeout=60, check=True)
    if Path(result.stdout.strip()).resolve() != Path(runtime["repo"]) / "models/rfd3/src/rfd3/__init__.py":
        raise ValueError("RFdiffusion3 import escaped pinned editable checkout")


def protocol(runtime):
    return {"generation": "official_rfd3_binder_sampler_with_bounded_single_axis_variants",
            "sampler_baseline": {"step_scale": 3.0, "gamma_0": 0.2},
            "sequence_design": "ProteinMPNN_v48_020",
            "mpnn_revision": runtime["mpnn_revision"], "mpnn_samples_per_backbone": 1,
            "mpnn_temperature": .1, "mpnn_backbone_noise": 0.0,
            "target_conditioning": "full_structure_fixed_sequence_and_atoms",
            "canonical_followup": "structure_refilter", "native_scores": "geometry_only",
            "target_crop": None, "ph_conditioned": False}


def definition():
    from .native import prepare, run
    return NativeMethod(provider="trex_rfdiffusion3.adapter:definition",
                        manifest=Path(__file__).with_name("method.json"), run=run,
                        validate_assets=validate_assets, validate_environment=validate_environment,
                        protocol=protocol, prepare=prepare)


def create_adapter():
    from trex.methods.adapters import create_adapter as create
    return create(definition())
