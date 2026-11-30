"""The target-frame strict scRMSD and the binder self-aligned diagnostic.

``canonical_af2_target_aligned`` measures the strict scRMSD axis as the binder Ca RMSD after
superposing the target. The binder self-aligned fit is the Kabsch optimum over *all* rigid
transforms of the same Ca set, so ``target_frame >= self_aligned`` pointwise: the target frame
can only tighten, never loosen. The self-aligned value remains computable as a diagnostic.
"""
from __future__ import annotations

import numpy as np
import pytest

from trex.af2_observation import recompute, self_aligned_scrmsd_ca

from trex.tests.fixtures.af2_observation_target_frame_rmsd import (  # noqa: F401
    CHAIN_RESIDUES,
    _c3_trimer,
    _binder,
    _arrays,
)


def _reference_target_frame(pred, ref, target_length):
    """The single-correspondence target-frame expression the evaluator must reproduce bit for bit."""
    pc, rc = pred[:target_length].mean(0), ref[:target_length].mean(0)
    centered_pred, centered_ref = pred[:target_length] - pc, ref[:target_length] - rc
    u, _, vh = np.linalg.svd(centered_pred.T @ centered_ref)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vh))
    delta = (pred[target_length:] - pc) @ (u @ correction @ vh) + rc - ref[target_length:]
    return float(np.sqrt(np.square(delta).sum(1).mean()))


def test_the_self_aligned_value_is_still_available_as_a_diagnostic():
    ref = np.concatenate([_c3_trimer(), _binder()])
    pred = ref.copy()
    pred[3 * CHAIN_RESIDUES:] += np.array([40.0, 0.0, 0.0])      # binder relocated bodily
    arrays = _arrays(ref, pred, 3 * CHAIN_RESIDUES)
    self_aligned = self_aligned_scrmsd_ca(arrays)
    assert self_aligned is not None and self_aligned == pytest.approx(0.0, abs=1e-9)
    # ... and it is NOT the strict axis: the strict value sees the 40 A relocation.
    assert recompute(arrays, "canonical_af2_target_aligned")["binder_scrmsd_ca"] == pytest.approx(40.0, abs=1e-6)


def test_the_self_aligned_diagnostic_returns_none_rather_than_a_number_on_bad_input():
    for bad in ({}, {"reference_CA": np.zeros((4, 3))},
                {"reference_CA": np.zeros((4, 3)), "prediction_CA": np.zeros((5, 3)),
                 "target_length": 2},
                {"reference_CA": np.full((4, 3), np.nan), "prediction_CA": np.zeros((4, 3)),
                 "target_length": 2}):
        assert self_aligned_scrmsd_ca(bad) is None


@pytest.mark.parametrize("seed", range(8))
def test_target_frame_is_never_below_self_aligned(seed):
    rng = np.random.default_rng(1000 + seed)
    ref = np.concatenate([_c3_trimer(seed), _binder(seed)])
    pred = ref + rng.normal(0.0, 2.0, size=ref.shape)
    pred[3 * CHAIN_RESIDUES:] += rng.normal(0.0, 12.0, size=3)
    arrays = _arrays(ref, pred, 3 * CHAIN_RESIDUES)
    assert recompute(arrays, "canonical_af2_target_aligned")["binder_scrmsd_ca"] >= self_aligned_scrmsd_ca(arrays) - 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_target_frame_recompute_is_bit_identical_to_the_reference_expression(seed):
    rng = np.random.default_rng(seed)
    ref = rng.normal(0.0, 10.0, size=(40, 3))
    pred = ref + rng.normal(0.0, 1.0, size=ref.shape)
    arrays = _arrays(ref, pred, 31)
    assert (recompute(arrays, "canonical_af2_target_aligned")["binder_scrmsd_ca"]
            == _reference_target_frame(pred, ref, 31))
