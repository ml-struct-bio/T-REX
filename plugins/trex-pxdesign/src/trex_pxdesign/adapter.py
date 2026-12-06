"""PXDesign registration and fail-closed runtime validation."""
from __future__ import annotations

from pathlib import Path
import os
import subprocess

from trex.methods.catalog import NativeMethod
from trex.methods.contracts import sha256
from .msa import MSA_MODES, alignment_provenance, msa_provenance, msa_records, target_msas


def validate_assets(runtime):
    # Full extended mode needs all four model/data groups. Every file actually
    # supplied under these roots must be pinned in the host asset manifest.
    assets = runtime["assets"]
    jax_cudnn = Path(runtime["jax_cudnn_dir"]).resolve()
    if not (jax_cudnn / "libcudnn.so.9").is_file():
        raise ValueError("PXDesign JAX requires pinned cuDNN 9.1 libraries")
    cudnn_files = [p for p in jax_cudnn.iterdir() if p.is_file()]
    if not cudnn_files or any(str(p.resolve()) not in assets for p in cudnn_files):
        raise ValueError("PXDesign JAX cuDNN 9.1 libraries are incompletely asset-pinned")
    cutlass = Path(runtime["cutlass_path"]).resolve()
    if not (cutlass / "include/cutlass/cutlass.h").is_file():
        raise ValueError("PXDesign CUTLASS v3.5.1 headers are missing")
    revision = subprocess.check_output(["git", "-C", str(cutlass), "rev-parse", "HEAD"], text=True).strip()
    if revision != "f7b19de32c5d1f3cedfc735c2849f12b537522ee":
        raise ValueError("PXDesign CUTLASS revision differs from v3.5.1")
    for key in ("checkpoint_dir", "af2_params_dir", "mpnn_weights_dir",
                "protenix_checkpoint_dir", "ccd_dir"):
        root = Path(runtime[key]).resolve()
        if not root.is_dir():
            raise ValueError(f"PXDesign missing {key}: {root}")
        files = [p for p in root.rglob("*") if p.is_file()]
        if not files or any(str(p.resolve()) not in assets for p in files):
            raise ValueError(f"PXDesign {key} is empty or incompletely asset-pinned")
    checkpoint = Path(runtime["checkpoint_dir"]) / "pxdesign_v0.1.0.pt"
    if not checkpoint.is_file() or str(checkpoint.resolve()) not in assets:
        raise ValueError("Pinned PXDesign diffusion checkpoint is missing")
    required = (
        Path(runtime["af2_params_dir"]) / "params_model_1.npz",
        *(Path(runtime["af2_params_dir"]) / f"params_model_{index}_ptm.npz"
          for index in range(1, 6)),
        Path(runtime["mpnn_weights_dir"]) / "vanilla_model_weights" / "v_48_020.pt",
        Path(runtime["protenix_checkpoint_dir"]) / "protenix_base_default_v0.5.0.pt",
        # Upstream download_inference_cache checks both mini checkpoints even
        # when extended evaluation uses the base Protenix model.
        Path(runtime["protenix_checkpoint_dir"]) / "protenix_mini_default_v0.5.0.pt",
        Path(runtime["protenix_checkpoint_dir"]) / "protenix_mini_tmpl_v0.5.0.pt",
    )
    if any(not path.is_file() or str(path.resolve()) not in assets for path in required):
        raise ValueError("PXDesign extended AF2/MPNN/Protenix checkpoint set is incomplete")
    weights_root = Path(runtime["tool_weights_root"]).resolve()
    if (Path(runtime["af2_params_dir"]).resolve() != weights_root / "af2"
            or Path(runtime["mpnn_weights_dir"]).resolve() != weights_root / "mpnn"):
        raise ValueError("PXDesignBench tool_weights_root must contain the pinned af2/mpnn directories")
    for record in msa_records(runtime).values():
        directory = Path(record["msa_dir"]).resolve()
        if not directory.is_dir():
            raise ValueError(f"PXDesign target MSA directory missing: {directory}")
        if any(str(p.resolve()) not in assets for p in directory.rglob("*") if p.is_file()):
            raise ValueError("PXDesign target MSA directory is incompletely asset-pinned")
        alignment_provenance(record, assets)


def validate_environment(runtime):
    # Run under the pinned native interpreter, never the host/controller env.
    result = subprocess.run(
        [runtime["python"], "-c", "import importlib.metadata as m; import pxdesign, pxdbench, protenix, colabdesign; "
         "assert m.version('pxdbench') == '0.1.2'; "
         "from pxdbench.tools.base import subprocess_environment; "
         "assert subprocess_environment(0, {'CUDA_VISIBLE_DEVICES': 'GPU-assigned'})['CUDA_VISIBLE_DEVICES'] == 'GPU-assigned'; "
         "print(pxdbench.__path__[0])"],
        cwd=runtime["repo"], capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise ValueError("PXDesign native imports failed: " + result.stderr[-2000:])
    native_bin = Path(runtime["python"]).parent
    cuda_bin = Path(runtime["cuda_home"]) / "bin"
    nvidia_root = Path(runtime["nvidia_package_root"])
    if not (Path(runtime["jax_cudnn_dir"]) / "libcudnn.so.9").is_file():
        raise ValueError("PXDesign JAX cuDNN 9.1 library missing")
    required_headers = {"cublas": "cublas_v2.h", "cusolver": "cusolverDn.h",
                        "cudnn": "cudnn.h", "curand": "curand.h",
                        "cusparse": "cusparse.h", "cufft": "cufft.h"}
    linker_alias = Path(runtime["cuda_link_lib"]) / "libcurand.so"
    expected_curand = nvidia_root / "curand/lib/libcurand.so.10"
    if (not (native_bin / "ninja").is_file() or not (cuda_bin / "nvcc").is_file()
            or any(not (nvidia_root / package / "include" / header).is_file()
                   for package, header in required_headers.items())
            or not linker_alias.is_symlink() or linker_alias.resolve() != expected_curand.resolve()):
        raise ValueError("PXDesign requires native ninja, CUDA headers and pinned curand linker alias")
    benchmark = Path(result.stdout.strip().splitlines()[-1]).resolve()
    for relative in ("globals.py", "pxd_configs/eval.py", "tools/base.py",
                     "tools/ptx/ptx.py", "tools/af2/af2_predictor.py",
                     "tools/protmpnn/vanilla_mpnn_predictor.py"):
        path = benchmark / relative
        if not path.is_file() or str(path) not in runtime["assets"]:
            raise ValueError(f"PXDesignBench installed source is not asset-pinned: {relative}")


def validate_dependencies(runtime, require_qualification):
    validate_environment(runtime)


def protocol(runtime):
    result = {"native_preset": "extended", "diffusion_steps_default": 400,
              "precision": "bf16", "fast_layer_norm": True,
              "deepspeed_evo_attention": True, "target_crop": None,
              "native_evaluators": ["AF2-IG", "Protenix"],
              "selection": "upstream_extended", "ranked_output_cap": 16}
    result["target_msas"] = msa_provenance(runtime)["target_msas"]
    return result


def resources(runtime):
    return {"PROTENIX_DATA_ROOT_DIR": str(Path(runtime["ccd_dir"]).resolve()),
            "TOOL_WEIGHTS_ROOT": str(Path(runtime["tool_weights_root"]).resolve()),
            "CUTLASS_PATH": str(Path(runtime["cutlass_path"]).resolve()),
            "CUDA_HOME": str(Path(runtime["cuda_home"]).resolve()),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}


def launch_environment(root, runtime):
    native_bin = str(Path(runtime["python"]).parent)
    cuda_bin = str(Path(runtime["cuda_home"]) / "bin")
    cuda_lib = str(Path(runtime["cuda_home"]) / "lib64")
    nvidia_root = Path(runtime["nvidia_package_root"]).resolve()
    includes = [str(path) for path in sorted(nvidia_root.glob("*/include")) if path.is_dir()]
    libraries = [str(path) for path in sorted(nvidia_root.glob("*/lib")) if path.is_dir()]
    link_lib = str(Path(runtime["cuda_link_lib"]).resolve())
    jax_cudnn = str(Path(runtime["jax_cudnn_dir"]).resolve())
    return {"PATH": os.pathsep.join((native_bin, cuda_bin, os.environ.get("PATH", ""))),
            "CPATH": os.pathsep.join((*includes, os.environ.get("CPATH", ""))),
            "LIBRARY_PATH": os.pathsep.join((link_lib, *libraries, os.environ.get("LIBRARY_PATH", ""))),
            "LD_LIBRARY_PATH": os.pathsep.join((jax_cudnn, cuda_lib, *libraries, os.environ.get("LD_LIBRARY_PATH", "")))}


def prepare(root, launch):
    from .native import prepare_input
    return prepare_input(root, launch)


def run(root, launch):
    from .native import run_pxdesign
    return run_pxdesign(root, launch)


def collect(root, launch):
    from .native import collect_pxdesign
    return collect_pxdesign(root, launch)


def definition():
    return NativeMethod(provider=__name__ + ":definition",
                        manifest=Path(__file__).with_name("pxdesign.json"),
                        run=run, collect=collect, prepare=prepare,
                        validate_assets=validate_assets, protocol=protocol,
                        resources=resources, launch_environment=launch_environment,
                        validate_environment=validate_environment,
                        validate_dependencies=validate_dependencies)


def create_adapter():
    from trex.methods.adapters import create_adapter as build
    return build(definition())
