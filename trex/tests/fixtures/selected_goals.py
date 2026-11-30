"""Activate explicit tools only in a test-owned, hash-bound target context."""
import hashlib
import json
import os
from pathlib import Path


def select_tools(monkeypatch, tools):
    path = Path(os.environ["TREX_TARGET_CONTEXT"])
    data = json.loads(path.read_text())
    data["objectives"]["secondary_goals"] = [{"id": "comparison",
        "description": "Compare the declared endpoint conditions.", "tools": list(tools)}]
    path.write_text(json.dumps(data))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())


def unavailable_proton(monkeypatch, adapter):
    """Existing failure-lane fixtures explicitly select an unavailable Proton tool."""
    from trex.execution import campaign_runtime as runtime
    if not os.environ.get("TREX_TARGET_CONTEXT"):
        from Bio.SeqUtils import seq1
        from trex.output_identity import chain_sequences
        sequence = seq1("".join(next(iter(chain_sequences(adapter.target_pdb).values()))))
        bind_tools(monkeypatch, adapter.archive.root / "fixture_target_context.json",
                   sequence, adapter.target.target_id, [runtime.PROTON_FAMILY])
    else:
        select_tools(monkeypatch, [runtime.PROTON_FAMILY])
    from trex.campaign_profiles import modern_reasoning
    if not modern_reasoning():
        monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    original = runtime.capabilities
    monkeypatch.setattr(runtime, "capabilities", lambda adapter: {**original(adapter),
        runtime.PROTON_FAMILY: {"executable": False, "unavailable_reason": "no_method_qualification_receipt_configured", "native_parameters": {}}})


def bind_tools(monkeypatch, path, sequence, target_id, tools):
    """Bind minimal real target/goal data for a low-level adapter fixture."""
    data = {"schema": "trex.target-context", "target": {"sequence": sequence,
        "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(), "residue_start": 1},
        "sources": {}, "claims": [], "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"},
            "secondary_goals": [{"id": "comparison", "description": "Compare declared conditions.", "tools": list(tools)}]}}
    path.write_text(json.dumps(data))
    monkeypatch.setenv("TREX_TARGET_CONTEXT", str(path))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setenv("TREX_TARGET_CONTEXT_TARGET_ID", target_id)
