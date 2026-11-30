"""Required advisory evaluations after canonical scoring; same worker/cost ledger."""
from __future__ import annotations
import hashlib
from ..schemas import ActionCandidate
from ..candidate_hypotheses import candidate_hypothesis_refs
from ..capability_registry import default_registry


def required_esm_candidates(records, source=None, existing=(), *, rejections=None):
    registry = default_registry()
    cap = registry.get("esmfold2_full")
    if cap is None:
        raise ValueError("Required full ESMFold2 adapter is not registered")
    prior = {c.parent_result_id for c in existing if c.method_family == "esmfold2_full"}
    source_refs = candidate_hypothesis_refs(source) if source is not None else []
    output = []
    for record in records:
        if (record.result_id in prior or record.exit_status != "ok"
                or not (record.method_family.startswith("complexa_") or record.method_family == "structure_refilter")
                or not all(k in record.metrics for k in ("pLDDT", "iPAE", "binder_scRMSD"))
                or not record.artifacts.get("pdb_path")):
            continue
        identity = hashlib.sha256(record.result_id.encode()).hexdigest()[:24]
        if cap.availability != "available" or not cap.runtime_bucket_id:
            if rejections is not None:
                rejections.append({"candidate_id": "assess_esmfold2_" + identity,
                    "reason": "Required full ESMFold2 unavailable: " + str(cap.availability)
                              if cap.availability != "available" else "Required full ESMFold2 runtime binding missing"})
            continue
        output.append(ActionCandidate(candidate_id="assess_esmfold2_" + identity,
            hypothesis_refs=list(source_refs), parent_result_id=record.result_id,
            method_family=cap.family, config_delta={}))
    return output
