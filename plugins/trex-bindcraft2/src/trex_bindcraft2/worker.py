"""Isolated BC2 worker entrypoint; no controller imports and no CPU fallback."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    manifest_path = Path(sys.argv[1]).resolve()
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    repo = Path(manifest["backend_repo"])
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       text=True, timeout=15).strip()
    if revision != manifest["backend_revision"]:
        raise ValueError("Backend revision changed after launch validation")
    # Match the native v1.0.4 revision stamp: untracked files also make a checkout dirty.
    if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True, timeout=15).strip():
        raise ValueError("Backend source changed after launch validation")
    for file, expected in ((root / manifest["settings_file"], manifest["settings_sha256"]),
                           (root / manifest["input_file"], manifest["target"]["sha256"]),
                           (Path(__file__), manifest["worker_sha256"])):
        if digest(file) != expected:
            raise ValueError(f"Worker input changed after validation: {file}")
    for state in manifest.get("target_profile", {}).get("states", []):
        if digest(root / state["input_file"]) != state["target"]["sha256"]:
            raise ValueError("Profile target changed after launch validation")
    if "target_profile" in manifest and digest(root / "target_profile.json") != manifest["target_profile"]["profile_sha256"]:
        raise ValueError("Target profile changed after launch validation")
    origin = Path(importlib.util.find_spec("bindcraft").origin).resolve()
    if origin != repo / "bindcraft/__init__.py":
        raise ValueError("BindCraft2 import escaped pinned environment")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 1 or not visible[0].strip() or visible[0] == "-1":
        raise ValueError("T-REX must assign exactly one visible worker GPU")
    # Reject inherited side channels into BC2; the manifest/settings are authoritative.
    for key in list(os.environ):
        if key.startswith("BINDCRAFT_"):
            del os.environ[key]
    os.environ["BINDCRAFT_AF2_PARAMS"] = manifest["af2_params"]
    os.environ["BINDCRAFT_MPNN_WEIGHTS"] = str(repo / "bindcraft/weights/proteinmpnn/weights_neutral")
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(root / "jax_cache")
    import jax
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise ValueError(f"Expected exactly one GPU; got {devices}")
    print(json.dumps({"event": "trex_bindcraft2_gpu_verified", "devices": [str(d) for d in devices],
                      "jax": jax.__version__, "backend_revision": revision}), flush=True)
    # exec releases the check's JAX state; the new program is still owned by the
    # controller's process group, including on timeout/cancellation.
    os.execv(sys.executable, [sys.executable, "-I", str(repo / "bindcraft.py"),
                             "design", str(root / manifest["settings_file"])])


if __name__ == "__main__":
    main()
