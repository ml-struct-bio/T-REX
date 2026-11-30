"""No heavy model imports; source/assets/route qualification must pass first."""
import os
from pathlib import Path
import re
import subprocess
from trex.methods.catalog import NativeMethod


def validate_assets(runtime):
    bundle = Path(runtime["model_bundle"])
    required = [bundle / "config.json", bundle / "model.safetensors"]
    pinned_paths = {str(Path(path).resolve()) for path in runtime["assets"]}
    if any(not p.is_file() or str(p.resolve()) not in pinned_paths for p in required):
        raise ValueError("RFD4-Proteina model bundle (config.json, model.safetensors) is not asset-pinned")
    if not re.fullmatch(r"[a-f0-9]{40}", runtime.get("hf_revision", "")):
        raise ValueError("Pin the immutable Hugging Face revision of the RFD4-Proteina model bundle")


def validate_environment(runtime):
    result = subprocess.run([runtime["python"], "-I", "-c",
        "import rfproteina, torch, cuequivariance_torch, atomworks, Bio; print(rfproteina.__file__)"],
        capture_output=True, text=True, timeout=300, check=True)
    origin = result.stdout.strip().splitlines()[-1]
    if Path(origin).resolve() != (Path(runtime["repo"]) / "src/rfproteina/__init__.py").resolve():
        raise ValueError("RFD4-Proteina import escaped the pinned editable checkout")
    generate = Path(runtime["python"]).parent / "rfd4-generate"
    if not generate.is_file() or not os.access(generate, os.X_OK):
        raise ValueError("RFD4-Proteina console script rfd4-generate is missing from the runtime")


def protocol(runtime):
    return {"generation": "official_rfd4_proteina_binder_recipe",
            "recycle_baseline": "medium/front_loaded", "nsteps_default": 60,
            "effective_sampling": "rfd4_sampling.json",
            "sequence_design": "native_codesign",
            "target_conditioning": "C_CRDGRP_target_backbone_one_group+C_SEQ",
            "target_output": "generated_complex_rigidly_framed_on_input_target",
            "weights_revision": runtime["hf_revision"], "refolding_oracle": None,
            "canonical_followup": "structure_refilter", "native_scores": "geometry_only",
            "target_crop": None, "ph_conditioned": False}


def launch_environment(root, runtime):
    # Persistent torch.compile cache as upstream's single-file blob; TORCHINDUCTOR_CACHE_DIR is
    # left unset so upstream uses node-local /tmp (rfproteina/utils/torch_compile.py:79-92).
    return {"TORCH_COMPILE_CACHE_BLOB": str(Path(runtime["compile_cache_blob"])),
            "PYTHONNOUSERSITE": "1"}


def prepare(root, launch):
    from .native import prepare as native_prepare
    return native_prepare(root, launch)


def run(root, launch):
    from .native import run as native_run
    return native_run(root, launch)


def collect(root, launch):
    from .native import collect as native_collect
    return native_collect(root, launch)


def definition():
    return NativeMethod(provider="trex_rfd4_proteina.adapter:definition",
                        manifest=Path(__file__).with_name("method.json"), run=run,
                        validate_assets=validate_assets, validate_environment=validate_environment,
                        protocol=protocol, prepare=prepare, collect=collect,
                        launch_environment=launch_environment)


def create_adapter():
    from trex.methods.adapters import create_adapter as create
    return create(definition())
