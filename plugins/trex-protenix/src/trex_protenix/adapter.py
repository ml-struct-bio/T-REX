"""Lightweight metadata and validation; no model import at registration."""
from pathlib import Path
from functools import partial
import os
import re
import math
from trex.methods.catalog import NativeMethod

from .constants import PROTENIX_PROTOCOL

def validate_assets(runtime):
    assets = runtime["assets"]
    data = Path(runtime["data_root"]).absolute()
    required = [data / "checkpoint/protenix-v2.pt", data / "common/components.cif",
                data / "common/components.cif.rdkit_mol.pkl"]
    msas = runtime.get("target_msas", {})
    if not msas or any(not re.fullmatch("[0-9a-f]{64}", key) for key in msas):
        raise ValueError("Protenix requires sequence-hash-indexed target MSAs")
    required.extend(Path(path).absolute() for path in msas.values())
    if any(str(path) not in assets for path in required):
        raise ValueError("Protenix checkpoint, CCD or target MSA is not pinned")

def resources(runtime):
    # An absolute Python path does not activate its bin directory. Native
    # Protenix may compile its CUDA extension on the first import.
    python_bin = Path(runtime["python"]).absolute().parent
    cuda_home = Path(runtime.get("cuda_home", "/missing")).absolute()
    cxx = Path(runtime.get("cxx", "/missing")).absolute()
    for name, executable in (("ninja", python_bin / "ninja"),
                             ("nvcc", cuda_home / "bin/nvcc"), ("C++ compiler", cxx)):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"Protenix requires executable {name}: {executable}")
    includes = runtime.get("cuda_include_dirs", [])
    if (not isinstance(includes, list) or any(not isinstance(p, str)
            or not Path(p).is_absolute() or not Path(p).is_dir() for p in includes)):
        raise ValueError("Protenix cuda_include_dirs must be existing absolute directories")
    return {"CUDA_HOME": str(cuda_home), "CXX": str(cxx), "CPATH": os.pathsep.join(includes),
            "PATH": os.pathsep.join((str(python_bin), str(cuda_home / "bin"), os.defpath))}

def protocol(runtime):
    return {"full_critic_ensemble": False, "fold_settings": PROTENIX_PROTOCOL,
            "guideflip_validation_protocol": None, "target_conditioning": "sequence"}

def validate_environment(runtime):
    import protenix
    if Path(protenix.__file__).resolve().parent != Path(runtime["repo"]).resolve() / "protenix":
        raise ValueError("Imported Protenix package differs from the pinned checkout")

def prepare(root, launch):
    from .native import prepare_input
    return prepare_input(root, launch)

def run(root, launch):
    from .native import run_protenix
    return run_protenix(root, launch)

def launch_environment(root, runtime):
    return {"PROTENIX_ROOT_DIR": runtime["data_root"], "TORCH_EXTENSIONS_DIR": str(root / "torch_extensions")}

def definition():
    return NativeMethod(provider=__name__ + ":definition",
                        manifest=Path(__file__).with_name("protenix_v2.json"),
                        run=run, prepare=prepare, launch_environment=launch_environment, validate_assets=validate_assets,
                        protocol=protocol, resources=resources, validate_environment=validate_environment)

def create_adapter():
    from trex.methods.adapters import create_adapter as build
    return build(definition())
