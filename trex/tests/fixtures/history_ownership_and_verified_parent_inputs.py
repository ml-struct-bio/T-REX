"""Fixtures and helpers that ``test_history_ownership_and_verified_parent_inputs.py`` shares with other test modules."""

import json
from trex.af2_observation import file_sha256
from trex.tests.fixtures.tranche_controller import bridge


def _measured_case(bridge, tmp_path, *, same_reference=False):
    adapter, _, native = bridge
    source = tmp_path / "measured_input.pdb"
    source.write_bytes(native.read_bytes() + b"REMARK measured design input\n")
    reference = source if same_reference else native
    prediction = tmp_path / "prediction.pdb"
    prediction.write_text("prediction must never become the parent\n")
    report = {
        "input_pdb": str(source),
        "execution_input": {"input_sha256": file_sha256(source)},
        "metric_audit": {"status": "passed", "metric_reference_pdb": str(reference),
                         "metric_reference_sha256": file_sha256(reference)},
    }
    report_path = tmp_path / "af2_report.json"
    report_path.write_text(json.dumps(report))
    row = {"method_family": "structure_refilter", "artifacts": {
        "pdb_path": str(prediction), "af2_report_path": str(report_path),
        "af2_report_sha256": file_sha256(report_path)}}
    return adapter, row, report_path, report, source, reference
