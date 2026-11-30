"""Explicit diagnostic definitions; independent of AF2 canonical scoring."""
from __future__ import annotations

import numpy as np
from .contracts import complex_identity, read_protein, residues


def coordinates(path, target, binder):
    identity = complex_identity(path, target, binder)
    model = read_protein(path)
    return [np.asarray([r["CA"].coord for r, _ in residues(model[identity[key]])], dtype=float)
            for key in ("target_chain", "binder_chain")]


def pose_agreement(predicted, reference, target, binder):
    """Binder CA RMSD after least-squares fit on all target CAs."""
    p_target, p_binder = coordinates(predicted, target, binder)
    r_target, r_binder = coordinates(reference, target, binder)
    if len(p_target) < 3 or np.linalg.matrix_rank(p_target - p_target.mean(0)) < 2:
        raise ValueError("Target does not support a rigid-body fit")
    p_center, r_center = p_target.mean(0), r_target.mean(0)
    u, _, vt = np.linalg.svd((p_target-p_center).T @ (r_target-r_center))
    d = np.eye(3)
    d[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ d @ vt
    fit_target = (p_target-p_center) @ rotation + r_center
    fit_binder = (p_binder-p_center) @ rotation + r_center
    return {"target_fit_ca_rmsd_angstrom": float(np.sqrt(np.mean(np.sum((fit_target-r_target)**2, axis=1)))),
            "binder_pose_ca_rmsd_angstrom": float(np.sqrt(np.mean(np.sum((fit_binder-r_binder)**2, axis=1))))}


def pae_metrics(pae, pdb, target, binder):
    """Report global interchain PAE and symmetric PAE over CA contacts <=8 A."""
    n, m = len(target), len(binder)
    pae = np.asarray(pae, dtype=float)
    if pae.shape != (n+m, n+m) or not np.isfinite(pae).all() or (pae < 0).any():
        raise ValueError("PAE token order/shape or values are invalid")
    target_xyz, binder_xyz = coordinates(pdb, target, binder)
    contact = np.linalg.norm(target_xyz[:, None] - binder_xyz[None, :], axis=-1) <= 8.0
    symmetric = (pae[:n, n:] + pae[n:, :n].T) / 2
    metrics = {"interchain_pae_mean_angstrom": float(symmetric.mean()),
               "interface_ca_contact_pairs_8A": int(contact.sum())}
    if contact.any():
        metrics["contact_pae_mean_angstrom_8A"] = float(symmetric[contact].mean())
    return metrics

def verify_token_order(complex_value, target, binder):
    """PAE rows must match the declared two-chain protein input, not just its length."""
    from Bio.SeqUtils import seq1
    observed = "".join(seq1(name, undef_code="X") for name in complex_value.sequence)
    labels = [complex_value.metadata.chain_lookup[int(i)] for i in complex_value.chain_id]
    if observed != target + binder or labels != ["A"] * len(target) + ["B"] * len(binder):
        raise ValueError("ESMFold2 token/chain order differs from the declared PAE partition")
