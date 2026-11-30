"""An SU-only structural campaign goal bound through the target-context environment (test helper)."""
import hashlib
import json
import tempfile
from pathlib import Path


def structural_goal(monkeypatch, target_id, *, sequence="A" * 8, secondary_goals=()):
    """Bind an SU-only target context (``objectives.allocation`` + ``secondary_goals``) to ``target_id``.

    A structural campaign always runs with a configured campaign goal; this is the smallest one.
    """
    context = {"schema": "trex.target-context",
               "target": {"sequence": sequence, "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                          "residue_start": 1},
               "sources": {}, "claims": [],
               "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"},
                              "secondary_goals": list(secondary_goals)}}
    path = Path(tempfile.mkdtemp(prefix="structural_goal_")) / "target_context.json"
    path.write_text(json.dumps(context))
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_TARGET_CONTEXT", str(path))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setenv("TREX_TARGET_CONTEXT_TARGET_ID", target_id)
    return path
