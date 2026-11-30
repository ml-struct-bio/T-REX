"""Fixtures and helpers that ``test_proton_retention.py`` shares with other test modules."""

from trex.identity import digest


def metrics(**updates):
    return {"pLDDT": 85., "ipTM": .8, "scRMSD": 2., "iPAE": .5, **updates}


def entry(i, axes=(1., 1., 1), molecule=None):
    return {"design_key": digest(i), "molecule_key": digest(molecule or str(i)),
            "comparison_group_id": digest("group"), "solver_seed": 0, "lambda": .3,
            "canonical_edit_count": axes[2], "canonical_evaluation_metrics": metrics(),
            "scores": {"H_stab": axes[0], "selective_energy": axes[1]}}
