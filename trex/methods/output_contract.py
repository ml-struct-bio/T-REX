"""CPU-only integrity checks shared by completion-marker method plugins."""
from __future__ import annotations

from .contracts import (complex_identity, digest, inside, sha256, target_identity,
                        translate_hotspots)


def validate_launch(directory, launch, context, *, refilter):
    if launch["protocol_sha256"] != digest(launch["protocol"]):
        raise ValueError("Launch protocol hash mismatch")
    target = launch["target"]
    actual = target_identity(inside(directory, target["file"]), target["chain"])
    if any(target[key] != value for key, value in actual.items()):
        raise ValueError("Launch target metadata differs from structure")
    if "hotspots_author" in launch and translate_hotspots(
            launch["hotspots_author"], target) != launch["hotspots_sequence"]:
        raise ValueError("Launch hotspot mapping differs from structure")
    parent = launch.get("parent")
    if refilter:
        if not parent or parent["result_id"] not in context.parent_ids:
            raise ValueError("Refilter parent differs from parser lineage")
        path = inside(directory, parent["file"])
        if sha256(path) != parent["sha256"]:
            raise ValueError("Parent changed since launch")
        complex_identity(path, target["sequence"], parent["binder_sequence"])
    elif parent is not None:
        raise ValueError("Root generator launch must not contain a refilter parent")


def validate_completion(launch, row, report, *, refilter):
    # A completion marker must commit to both artifacts that enter the archive.
    if not {row["pdb"], row["assessment"]} <= row["files"].keys():
        raise ValueError("Completion marker omits required artifact hashes")
    expected = {
        "schema": "trex.method-assessment.v1", "status": "completed",
        "family": launch["family"], "target_id": launch["target_id"],
        "target_sequence": launch["target"]["sequence"],
        "binder_sequence": row["binder_sequence"], "parent": launch.get("parent"),
        "protocol_sha256": launch["protocol_sha256"], "protocol": launch["protocol"],
        "metrics": row["metrics"],
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Assessment differs from completion/launch: {key}")
    if refilter and row["binder_sequence"] != launch["parent"]["binder_sequence"]:
        raise ValueError("Refilter output changed the selected parent binder sequence")
