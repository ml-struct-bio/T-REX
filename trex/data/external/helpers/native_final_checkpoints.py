"""Preserve generated finals before native scoring; never assign metric credit.

Enabled only by the existing strict AF2/progress contract. Intermediate search
lookaheads do not call this helper. No GPU imports or scientific transformations.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def checkpoint_final_pdbs(paths, *, target_chain, binder_chain, metadata_tags=None):
    progress = os.environ.get("TREX_AF2_PROGRESS_JSONL")
    if os.environ.get("TREX_AF2_STRICT_VERIFICATION") != "1" or not progress:
        return None
    candidate = os.environ.get("TREX_CANDIDATE_ID")
    protocol = os.environ.get("TREX_AF2_PROGRESS_PROTOCOL_ID")
    if not candidate or not protocol:
        raise ValueError("Final checkpoint requires candidate and launch protocol identity")
    root = Path(progress).resolve().parent / "native_final_checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="finals_", dir=root))
    rows = []
    for index, source in enumerate(paths):
        data = Path(source).read_bytes()
        destination = directory / f"sample_{index:05d}.pdb"
        with destination.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        rows.append({"index": index, "path": destination.name,
                     "sha256": hashlib.sha256(data).hexdigest(),
                     "source_name": Path(source).name,
                     "metadata_tag": metadata_tags[index] if metadata_tags is not None else None})
    manifest = {"schema_version": "trex.native-final-checkpoint.v1",
                "candidate_id": candidate, "protocol_id": protocol,
                "stage": "generated_before_native_reward", "metric_status": "unmeasured",
                "target_chain": target_chain, "binder_chain": binder_chain,
                "count": len(rows), "structures": rows,
                "interpretation": "Raw checkpoint only; consult separate native/canonical results for scores. No automatic admission or success credit."}
    pending = directory / "manifest.json.tmp"
    with pending.open("x") as handle:
        json.dump(manifest, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(directory / "manifest.json")
    return directory / "manifest.json"
