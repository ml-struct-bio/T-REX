"""No heavy model imports; source/assets/route qualification must pass first."""
import os
from pathlib import Path
import subprocess
from trex.methods.catalog import NativeMethod

# Upstream loads these from <af_params_dir>/params; af_params_dir defaults to the checkout.
AF2_PARAMS = ([f"params_model_{i}_multimer_v3.npz" for i in range(1, 6)]
              + [f"params_model_{i}_ptm.npz" for i in range(1, 6)])


def validate_assets(runtime):
    params = Path(runtime["repo"]) / "params"
    pinned = {str(Path(path).resolve()) for path in runtime["assets"]}
    files = [p for p in params.rglob("*") if p.is_file()] if params.is_dir() else []
    if (not files or any(str(p.resolve()) not in pinned for p in files)
            or any(not (params / name).is_file() for name in AF2_PARAMS)):
        raise ValueError("BindCraft AF2 parameters in <repo>/params are missing or not completely asset-pinned")
    for tool in ("dssp", "DAlphaBall.gcc"):
        if not os.access(Path(runtime["repo"]) / "functions" / tool, os.X_OK):
            raise ValueError(f"BindCraft functions/{tool} is not executable (chmod +x, as upstream's installer does)")


def validate_environment(runtime):
    subprocess.run([runtime["python"], "-I", "-c", "import colabdesign, pyrosetta, jax, pandas, Bio"],
                   capture_output=True, text=True, timeout=300, check=True)


def protocol(runtime):
    return {"generation": "official_bindcraft_v1", "filters": "settings_filters/default_filters.json",
            "advanced_settings_default": "settings_advanced/default_4stage_multimer.json",
            "af2_params": "<repo>/params", "trajectory_seeds": "drawn by upstream",
            "returned_designs": "every MPNN design scored by BindCraft, passed or failed its filters",
            "canonical_followup": "structure_refilter", "native_scores": "bindcraft_af2_rosetta_diagnostic",
            "target_crop": None, "ph_conditioned": False}


def definition():
    from .native import collect, prepare, run
    return NativeMethod(provider="trex_bindcraft.adapter:definition",
                        manifest=Path(__file__).with_name("method.json"), run=run,
                        validate_assets=validate_assets, validate_environment=validate_environment,
                        protocol=protocol, prepare=prepare, collect=collect)


def create_adapter():
    from trex.methods.adapters import create_adapter as create
    return create(definition())
