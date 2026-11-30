"""Fixtures and helpers that ``test_af2_refilter_strict_basis.py`` shares with other test modules."""
from __future__ import annotations

import json
from pathlib import Path
from trex.output_parsers.af2_refilter import parse_af2_refilter_output
from trex.output_parsers.types import ParserContext
from trex.tests.fixtures.binder_aligned_report import report


def _write_report(tmp_path: Path, *, model_names) -> Path:
    out = tmp_path / "af2_out"
    out.mkdir(parents=True, exist_ok=True)
    input_pdb = out / "input.pdb"
    prediction = out / "pred.pdb"
    structure = (
        "ATOM      1  CA  HIS A 370       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA B   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    input_pdb.write_text(structure)
    prediction.write_text(structure.replace("A 370", "A   1"))
    (out / "af2_refilter_result.json").write_text(json.dumps({
        "schema_version": "af2_refilter_result.v1",
        "input_pdb": str(input_pdb),
        "target_chain": "A",
        "binder_chain": "B",
        "metrics": {
            "plddt": 0.95,             # -> pLDDT 95.0 (passes >= 90)
            "i_pae": 0.10,             # passes <= 7/31
            "binder_scrmsd_ca": 1.0,   # passes <= 1.5
            "iptm": 0.8,
            "model_names": model_names,
            "predicted_pdb": str(out / "pred.pdb"),
        },
    }))
    return out


def _ctx(role: str = "") -> ParserContext:
    return ParserContext(
        target_id="t1", runtime_bucket_id="rb1", candidate_id="cand1",
        parent_ids=["cand1"], method_family="structure_refilter",
        parent_result_id="g1", refilter_role=role,
    )


def _parse_audited(tmp_path: Path, report: dict, role: str = ""):
    """Parse the synthetic audited report (test_modern_binder_v2's ``report`` fixture, written into
    ``tmp_path``) as the campaign parser does under structural_campaign <-> canonical_af2_binder_aligned."""
    (tmp_path / "af2_refilter_result.json").write_text(json.dumps(report))
    return parse_af2_refilter_output(tmp_path, ParserContext(
        target_id="t1", runtime_bucket_id="rb1", candidate_id="cand1",
        parent_ids=["cand1"], method_family="structure_refilter",
        parent_result_id="g1", refilter_role=role, binder_chain="D", target_chains_csv="A,B,C",
    ))[0]
