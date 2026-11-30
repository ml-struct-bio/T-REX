"""Runtime resolution of the prepared (or native default) Complexa config directory."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

CONFIG_ENV = "TREX_COMPLEXA_CONFIG_DIR"


def config_directory(repo: Path) -> Path:
    """Use a prepare-owned config directory, or the unchanged native default."""
    configured = os.environ.get(CONFIG_ENV)
    if not configured:
        return Path(repo) / "configs"
    directory = Path(configured)
    binding = json.loads((directory.parent / "binding.json").read_text())
    if (binding.get("schema") != "trex.complexa-target-binding.v1"
            or binding.get("generation_repo") != str(Path(repo).resolve())
            or binding.get("config_directory") != str(directory.resolve())):
        raise ValueError("Prepared Complexa config belongs to a different generation checkout/directory")
    for name in ("target_pdb", "constraint"):
        if _sha(Path(binding[name + "_path"])) != binding[name + "_sha256"]:
            raise ValueError(f"Prepared Complexa {name} changed after preparation")
    return directory


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
