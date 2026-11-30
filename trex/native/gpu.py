"""Physical GPU selection for worker subprocesses."""
from __future__ import annotations

import os


def physical_gpu(index: str) -> str:
    """Resolve a logical index through Slurm's mask, including UUID masks."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not mask:
        return index
    devices = mask.split(",")
    if int(index) >= len(devices):
        raise ValueError(f"logical GPU {index} is outside allocated mask")
    return devices[int(index)]
