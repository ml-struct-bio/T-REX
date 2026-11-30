"""Fixtures and helpers that ``test_af2_observation_target_frame_rmsd.py`` shares with other test modules."""
from __future__ import annotations

import math
import numpy as np


CHAIN_RESIDUES = 24


def _rotation_z(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    return np.array([[math.cos(angle), -math.sin(angle), 0.0],
                     [math.sin(angle), math.cos(angle), 0.0],
                     [0.0, 0.0, 1.0]])


C3 = _rotation_z(120.0)


def _chain(seed: int = 0) -> np.ndarray:
    """One deterministic, non-degenerate chain sitting off the C3 axis."""
    rng = np.random.default_rng(seed)
    return np.array([20.0, 0.0, 0.0]) + rng.normal(0.0, 4.0, size=(CHAIN_RESIDUES, 3))


def _c3_trimer(seed: int = 0) -> np.ndarray:
    chain = _chain(seed)
    return np.concatenate([chain @ np.linalg.matrix_power(C3, k).T for k in range(3)])


def _binder(seed: int = 7) -> np.ndarray:
    """A small binder parked against chain 0."""
    rng = np.random.default_rng(seed)
    return np.array([28.0, 2.0, 0.0]) + rng.normal(0.0, 1.5, size=(9, 3))


def _arrays(ref: np.ndarray, pred: np.ndarray, target_length: int) -> dict:
    n = len(ref)
    return {"plddt_0_1": np.full(n, 0.5), "pae_A": np.zeros((n, n)),
            "reference_CA": ref, "prediction_CA": pred,
            "seq_mask": np.ones(n), "reference_CA_mask": np.ones(n),
            "target_length": np.int64(target_length)}
