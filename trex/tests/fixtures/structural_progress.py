"""Fixtures and helpers that ``test_structural_progress.py`` shares with other test modules."""


def canonical(p=90., i=7/31, r=1.49, classification="strict"):
    return {"metrics": {"pLDDT": p, "iPAE": i, "binder_scRMSD": r},
            "bins": {"observation_profile": "canonical_af2_target_aligned", "evaluation_status": "complete",
                     "canonical_primary": "true", "canonical_evaluation_class": classification}}
