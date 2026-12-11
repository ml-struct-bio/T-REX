"""No heavy model imports; source/assets/route qualification must pass first."""
from pathlib import Path
import subprocess
from trex.methods.catalog import NativeMethod


def validate_assets(runtime):
    # Compute nodes run offline (HF_HUB_OFFLINE=1): every file of the model cache is pinned.
    cache = Path(runtime["cache"])
    pinned = {str(Path(path).resolve()) for path in runtime["assets"]}
    files = [p for p in cache.rglob("*") if p.is_file()] if cache.is_dir() else []
    if not files or any(str(p.resolve()) not in pinned for p in files):
        raise ValueError("BoltzGen cache is empty or not completely asset-pinned")
    if not (Path(runtime["python"]).parent / "boltzgen").is_file():
        raise ValueError("The boltzgen command is missing next to the runtime Python")


def validate_environment(runtime):
    result = subprocess.run([runtime["python"], "-I", "-c",
        "import boltzgen, gemmi, torch, Bio; print(boltzgen.__file__)"],
        capture_output=True, text=True, timeout=300, check=True)
    if Path(result.stdout.strip()).resolve() != Path(runtime["repo"]) / "src/boltzgen/__init__.py":
        raise ValueError("BoltzGen import escaped the pinned editable checkout")


def protocol(runtime):
    return {"generation": "official_boltzgen_pipeline", "protocol": "protein-anything",
            "budget": 4, "other_settings": "upstream defaults", "seed": "not exposed by upstream CLI",
            "binding_residues": "chain-local residue order (label_seq of a PDB without SEQRES)",
            "returned_designs": "upstream final quality and diversity set",
            "canonical_followup": "structure_refilter", "native_scores": "boltzgen_refold_diagnostic",
            "target_crop": None, "ph_conditioned": False}


def definition():
    from .native import collect, prepare, run
    return NativeMethod(provider="trex_boltzgen.adapter:definition",
                        manifest=Path(__file__).with_name("method.json"), run=run,
                        validate_assets=validate_assets, validate_environment=validate_environment,
                        protocol=protocol, prepare=prepare, collect=collect)


def create_adapter():
    from trex.methods.adapters import create_adapter as create
    return create(definition())
