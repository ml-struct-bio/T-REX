"""Verify a fixed native/L receipt before admitting its runtime to a new smoke.

The derived plugin receipt covers native execution and canonical L only. It
cannot grant an adaptive/production capability or qualify an unexecuted count.
"""
import json
import math
from pathlib import Path

from trex.af2_observation import file_sha256
from trex.identity import atomic_json
from trex.methods import adapters
from trex.methods.catalog import definition_for


def verify_fixed_metrics(metrics, measured):
    """Fixed harness keeps refold_*; adaptive L additionally exposes canonical names.

    Require an entire explicit triple, checking both copies if both are present.
    This comparison does not promote the fixed rows into campaign SU evidence.
    """
    expected = {"pLDDT": measured["plddt"]*100, "iPAE": measured["i_pae"],
                "binder_scRMSD": measured["binder_scrmsd_ca"]}
    complete = False
    for prefix in ("", "refold_"):
        present = [prefix + key in metrics for key in expected]
        if any(present) and not all(present):
            raise ValueError("Partial archived metric namespace")
        if not all(present):
            continue
        complete = True
        for key, value in expected.items():
            actual = metrics[prefix + key]
            if type(actual) not in (int, float) or not math.isclose(actual, value, rel_tol=0, abs_tol=1e-6):
                raise ValueError("Raw and archived canonical metric disagreement")
    if not complete:
        raise ValueError("No complete archived L metric namespace")


def derive_plugin_receipt(folder, family, audit, destination, *, launch_path=None):
    """Require actual protocol fingerprints to equal the presently executing code."""
    launch_path = Path(launch_path) if launch_path is not None else Path(folder) / "native/results/launch.json"
    launch = json.loads(launch_path.read_text())
    if audit.get("status") != "passed" or audit.get("family") != family:
        raise ValueError("A passed same-family native/L audit is required")
    if file_sha256(Path(audit["fixed_report"])) != audit["fixed_report_sha256"]:
        raise ValueError("Fixed report changed after audit")
    runtime, asset = adapters.check_runtime(family, require_qualification=False)
    definition = definition_for(family)
    expected = {"integration_sha256": adapters.integration_hash(),
                "environment_sha256": adapters.environment_hash(runtime),
                "asset_digest": asset, "worker_sha256": file_sha256(Path(adapters.__file__).with_name("worker.py")),
                "plugin_source_sha256": definition.source_hash()}
    if launch["family"] != family or any(launch["protocol"].get(k) != v for k, v in expected.items()):
        raise ValueError("Executed native protocol differs from current runtime; rerun required")
    result = {**expected, "family": family, "status": "passed",
              "adapter_sha256": file_sha256(Path(adapters.__file__)),
              "evidence_report": audit["fixed_report"], "evidence_report_sha256": audit["fixed_report_sha256"],
              "native_launch_sha256": file_sha256(launch_path), "audit": audit,
              "limitation": "Fixed native plus canonical L; no optional R, adaptive or production qualification"}
    atomic_json(Path(destination), result)
    return result


def derive_tranche_plugin_receipt(folder, family, audit_path, destination):
    """Bridge an independently audited tranche run to the native runtime gate only.

    This does not create a method-domain or feedback/production qualification.
    The source run, manifest and audit files are never rewritten.
    """
    folder, audit_path, destination = Path(folder), Path(audit_path), Path(destination)
    if destination.exists():
        raise ValueError("Qualification receipt already exists")
    audit = json.loads(audit_path.read_text())
    report_path, manifest_path = folder / "run_result.json", folder / "manifest.json"
    report, manifest = json.loads(report_path.read_text()), json.loads(manifest_path.read_text())
    if (audit.get("status") != "passed" or report.get("status") != "passed"
            or report.get("native_family") != family or manifest.get("native_family") != family
            or audit.get("result_sha256") != file_sha256(report_path)
            or audit.get("manifest_sha256") != file_sha256(manifest_path)
            or report.get("source_manifest_sha256") != file_sha256(manifest_path)):
        raise ValueError("Tranche audit/result/manifest binding differs")
    count = manifest.get("native_output_count")
    batches = report["ledger"]["batches"]
    if type(count) is not int or count < 1 or len(batches) != 1:
        raise ValueError("Expected one bounded native batch")
    candidate_id, batch = next(iter(batches.items()))
    if (audit.get("coverage") != batch or audit.get("requested_outputs") != count
            or batch.get("final_rows") != count or not batch.get("pool_evaluation_complete")
            or batch.get("incomplete") != 0 or batch.get("valid_canonical_evaluation_complete", 0) < 1
            or not report.get("controller_reopened")
            or report["ledger"].get("reserved_gpu_h") != 0
            or audit.get("archive_id") != report["ledger"].get("archive_id")):
        raise ValueError("Incomplete or mismatched tranche coverage")
    # Every raw report is still bound to the completed independent audit.
    for raw in audit["raw_reports"]:
        if file_sha256(Path(raw["path"])) != raw["sha256"]:
            raise ValueError("Raw canonical report changed after audit")
    if len(audit["raw_reports"]) != batch["valid_canonical_evaluation_complete"]:
        raise ValueError("Raw canonical coverage differs")
    if Path(candidate_id).name != candidate_id or candidate_id in {".", ".."}:
        raise ValueError("Invalid native candidate path")
    launch_path = folder / "archive/worker_outputs" / candidate_id / "results/launch.json"
    launch = json.loads(launch_path.read_text())
    if launch.get("candidate_id") != candidate_id:
        raise ValueError("Native launch candidate differs")
    completed = list(launch_path.parent.glob("completed_*.json"))
    if len(completed) != count or any(
            json.loads(p.read_text()).get("launch_sha256") != file_sha256(launch_path) for p in completed):
        raise ValueError("Native completion/launch binding differs")
    bridge = {"status": "passed", "family": family,
              "fixed_report": str(report_path), "fixed_report_sha256": file_sha256(report_path),
              "independent_audit": {"path": str(audit_path), "sha256": file_sha256(audit_path)},
              "executed_count": count, "executed_length": manifest.get("binder_length"),
              "scope": "fixed_native_L_only", "production_qualified": False}
    return derive_plugin_receipt(folder, family, bridge, destination, launch_path=launch_path)
