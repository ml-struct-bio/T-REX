"""The SU-minting strict gate must be a FIXED function of the design: only the
CANONICAL single-config AF2 score (a canonical score-conversion) writes the
strict keys and mints SU. A config-varying re-fold — an intentional
parent_model_refold OR a multi-model ensemble — is a different MEASUREMENT of the
same design, so it is recorded as ADVISORY (refold_*) and never mints SU. This
stops re-folding a near-miss under a friendlier AF2 config until it passes."""
from __future__ import annotations
from unittest.mock import patch

import hashlib
import json
from pathlib import Path

from trex.output_parsers.af2_refilter import parse_af2_refilter_output
from trex.output_parsers.types import ParserContext
from trex.refilter_roles import (
    CANONICAL_SCORE_CONVERSION,
    PARENT_MODEL_REFOLD,
)
from trex.success_criteria import is_strict_success
from trex.tests.fixtures.binder_aligned_report import report  # noqa: F401  synthetic audited AF2 report (canonical branch)

import pytest


from trex.tests.fixtures.af2_refilter_strict_basis import _write_report, _ctx, _parse_audited  # noqa: F401


def test_canonical_single_model_with_chain_identity_mints_strict_su(tmp_path: Path, report, structural_campaign_profile):
    # The campaign branch: an audited single-model canonical AF2 report (seed 0, af2_refold).
    rec = _parse_audited(tmp_path, report, CANONICAL_SCORE_CONVERSION)
    assert rec.bins["evaluation_status"] == "complete"
    assert is_strict_success(rec.metrics)
    assert rec.metrics["pLDDT"] == pytest.approx(95.0)  # recomputed from the audited float32 pLDDT array
    assert rec.bins["af2_chain_identity"] == "verified"
    assert rec.bins["af2_strict_basis"] == "canonical"


def test_single_model_parent_model_refold_is_advisory(tmp_path: Path):
    # The key behaviour: an intentional re-fold (e.g. different recycles)
    # is advisory even with a single model — the SAME passing metrics do NOT mint SU.
    rec = parse_af2_refilter_output(
        _write_report(tmp_path, model_names=["model_1_multimer_v3"]),
        _ctx(PARENT_MODEL_REFOLD))[0]
    assert not is_strict_success(rec.metrics)
    assert "pLDDT" not in rec.metrics and "iPAE" not in rec.metrics
    assert rec.metrics["refold_pLDDT"] == 95.0
    assert rec.metrics["refold_iPAE"] == 0.10
    assert rec.bins["af2_strict_basis"] == "advisory_refold"


def test_ensemble_is_advisory_even_without_refold_role(tmp_path: Path):
    # Defensive: a multi-model ensemble is advisory regardless of the role tag.
    model_names = [
        "model_1_multimer_v3", "model_2_multimer_v3", "model_3_multimer_v3",
        "model_4_multimer_v3", "model_5_multimer_v3",
    ]
    rec = parse_af2_refilter_output(
        _write_report(tmp_path, model_names=model_names), _ctx(CANONICAL_SCORE_CONVERSION))[0]
    assert not is_strict_success(rec.metrics)
    assert rec.metrics["refold_pLDDT"] == 95.0
    assert rec.bins["af2_strict_basis"] == "advisory_refold"
    assert "af2_model_count" not in rec.bins
    report_bytes = Path(rec.artifacts["af2_report_path"]).read_bytes()
    assert hashlib.sha256(report_bytes).hexdigest() == rec.artifacts["af2_report_sha256"]
    assert json.loads(report_bytes)["metrics"]["model_names"] == model_names


def test_string_model_names_ensemble_is_advisory(tmp_path: Path):
    rec = parse_af2_refilter_output(_write_report(
        tmp_path, model_names="model_1_multimer_v3,model_2_multimer_v3"), _ctx())[0]
    assert not is_strict_success(rec.metrics)
    assert rec.metrics["refold_pLDDT"] == 95.0
    assert rec.bins["af2_strict_basis"] == "advisory_refold"


@pytest.mark.native_library  # unaudited legacy-unrecorded report path of the AF2 parser (native_af2 only)
@patch.dict("os.environ", {"TREX_CANONICAL_OBSERVATION_PROFILE": "native_af2",
                           "TREX_AF2_PROTOCOL": "af2_legacy_refold"})
def test_missing_role_and_identity_does_not_mint_strict(tmp_path: Path):
    # Historical reports without a chain map remain diagnostic, not SU evidence.
    out = tmp_path / "af2_out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "af2_refilter_result.json").write_text(json.dumps({
        "metrics": {"plddt": 0.95, "i_pae": 0.10, "binder_scrmsd_ca": 1.0},
    }))
    rec = parse_af2_refilter_output(out, _ctx())[0]
    assert not is_strict_success(rec.metrics)
    assert rec.bins["af2_strict_basis"] == "canonical"
