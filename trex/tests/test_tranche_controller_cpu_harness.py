"""Deterministic W=2 CPU harness over the real controller loop (slow).

Each scenario runs the real TrancheController and trex.controller main loop with
two workers, fake CPU children and a scripted Supervisor/operator stub
(trex/tests/fixtures/tranche_harness.py); `scripts/run_tranche_harness.py` writes
the same checks as a JSON receipt.
"""
import pytest

from trex.tests.fixtures.tranche_harness import SCENARIOS, run_all, run_one


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_harness_scenario(name, tmp_path):
    result = run_one(name, tmp_path)
    assert result["error"] is None, result["error"]
    failed = [c for c in result["checks"] if not c["pass"]]
    assert result["checks"] and not failed, failed


@pytest.mark.slow
def test_harness_receipt_is_self_describing(tmp_path):
    receipt = run_all(tmp_path, ["launch_exception"])
    assert receipt["schema"] == "trex.tranche-harness-receipt.v1" and receipt["passed"]
    assert receipt["scenarios"][0]["summary"]["launches"] and len(receipt["receipt_sha256"]) == 64
    assert "no GPU" in receipt["scope"]
