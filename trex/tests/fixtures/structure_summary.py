"""Fixtures and helpers that ``test_structure_summary.py`` shares with other test modules."""

import hashlib
import numpy as np


def _row(tmp_path, *, pae_value=5.0, offset=6.0, sha=None):
    t, b = 6, 4
    target = np.array([[i * 3.8, 0.0, 0.0] for i in range(t)])
    binder = np.array([[i * 3.8, offset, 0.0] for i in range(b)])  # first 4 target residues within 8 A
    ca = np.vstack([target, binder])
    pae = np.full((t + b, t + b), 25.0)
    pae[t:, :t] = pae_value
    pae[:t, t:] = pae_value + 2.0
    plddt = np.linspace(0.6, 0.95, t + b)
    path = tmp_path / "af2_confidence.npz"
    np.savez(path, pae_A=pae, plddt_0_1=plddt, prediction_CA=ca, target_length=np.int64(t),
             native_iptm=np.float64(0.81), native_ptm=np.float64(0.9), seq_mask=np.ones(t + b))
    digest = sha or hashlib.sha256(path.read_bytes()).hexdigest()
    return {"artifacts": {"af2_confidence_file": str(path), "af2_confidence_sha256": digest},
            "bins": {"canonical_evaluation_class": "strict", "af2_site_status": "direct_contact_5A", "unrelated": 1}}
