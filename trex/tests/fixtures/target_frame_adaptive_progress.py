"""Fixtures and helpers that ``test_target_frame_adaptive_progress.py`` shares with other test modules."""


def event(t=5300, *, trial="a", protocol="p", work=1, plddt=70, ipae=.2, rmsd=3):
    return {"schema_version": 1, "event": "progress", "timestamp": t,
            "candidate_id": "c",
            "protocol_id": protocol, "trial_id": trial, "completed_work": work,
            "phase": "af2_score", "canonical_metrics":
            {"pLDDT": plddt, "iPAE": ipae, "binder_scRMSD": rmsd}}
