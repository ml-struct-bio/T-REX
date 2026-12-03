"""Last-resort packing and parent-import geometry reviews.

* The last-resort packing step keeps the Planner's shared_native_parameters (action contract).
* A binder-aligned parent import binds the full-target geometry review (subject_sha256); target-frame
  keeps its full-ECD schema; subject, target profile, reviewer/rationale and backing hashes stay enforced.

Synthetic fixtures only; no provider, GPU or network call.
"""
from __future__ import annotations

import copy
from pathlib import Path
import json

import pytest

from trex import campaign_contract, planner
from trex.llm.context_packing import pack
from trex.tests.fixtures import prompt_growth as growth

SMALL = dict(n_rows=120, n_decisions=10, n_failing=2, n_open=2, n_cards=8, n_groups=2, n_plans=4)


@pytest.fixture
def modern(monkeypatch, tmp_path):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))


# ----------------------------------------------------------------------------- last-resort packing

def test_planner_emergency_keeps_every_complexa_native_domain(modern):
    context = growth.build_context(**SMALL)
    evidence = growth.evidence(context)
    body = json.loads(planner.build_user_prompt(evidence, growth.active_cards(SMALL["n_cards"]), []))
    body = copy.deepcopy(body)
    body["task_context"]["oversized_unknown_member"] = {"blob": "b" * 250000}
    payload, receipt = pack(body, campaign_contract.system_prompt("planner"))
    assert receipt["transmitted_receipt"]["last_step"] == "core_emergency"
    tc = json.loads(payload)["task_context"]
    assert tc["oversized_unknown_member"]["omitted_by_packing"]
    shared = tc.get("shared_native_parameters")
    assert isinstance(shared, dict) and not shared.get("omitted_by_packing"), "shared domains must stay whole"
    complexa = [f for f, c in tc["methods"].items()
                if f.startswith("complexa_") and isinstance(c, dict) and c.get("shared_native_parameters")]
    assert complexa, "fixture must exercise the shared Complexa domains"
    for family in complexa:
        cap = tc["methods"][family]
        shown = {**shared[cap["shared_native_parameters"]], **cap["native_parameters"]}
        assert set(shown) == set(context["capabilities"][family]["native_parameters"]), family


# ----------------------------------------------------------------------------- full-target geometry review

def _review_file(tmp_path, name, body):
    from trex.af2_observation import file_sha256
    path = tmp_path / name
    path.write_text(json.dumps(body))
    return {"path": str(path), "sha256": file_sha256(path)}


def _backing(tmp_path):
    from trex.af2_observation import file_sha256
    art = tmp_path / "prediction.pdb"
    art.write_text("ATOM\n")
    return {str(art): file_sha256(art)}


def test_modern_import_binds_the_full_target_review(tmp_path):
    from trex.proton.registry import GEOMETRY_SCHEMAS, _bound_review
    subject, target = "a" * 64, "b" * 64
    body = {"schema": "trex.full-target-geometry-review.v1", "subject_sha256": subject,
            "target_profile_sha256": target, "status": "clear",
            "review": {"reviewer": "reviewer", "rationale": "cleft engaged", "files": _backing(tmp_path)}}
    spec = _review_file(tmp_path, "modern.json", body)
    assert _bound_review(spec, parent_sha=subject, target_sha=target, schema=GEOMETRY_SCHEMAS)["status"] == "clear"
    # Target-frame keeps its own schema: the full-target review is refused there.
    with pytest.raises(ValueError, match="another parent or target"):
        _bound_review(spec, parent_sha=subject, target_sha=target, schema="trex.full-ecd-geometry-review.v1")
    # Subject and target profile stay bound.
    with pytest.raises(ValueError, match="another parent or target"):
        _bound_review(spec, parent_sha="c" * 64, target_sha=target, schema=GEOMETRY_SCHEMAS)
    with pytest.raises(ValueError, match="another parent or target"):
        _bound_review(spec, parent_sha=subject, target_sha="d" * 64, schema=GEOMETRY_SCHEMAS)


def test_modern_review_still_needs_provenance_and_unchanged_artifacts(tmp_path):
    from trex.proton.registry import GEOMETRY_SCHEMAS, _bound_review
    subject, target = "a" * 64, "b" * 64
    base = {"schema": "trex.full-target-geometry-review.v1", "subject_sha256": subject,
            "target_profile_sha256": target, "status": "clear"}
    no_reviewer = _review_file(tmp_path, "r1.json", {**base, "review": {"rationale": "x", "files": _backing(tmp_path)}})
    with pytest.raises(ValueError, match="provenance"):
        _bound_review(no_reviewer, parent_sha=subject, target_sha=target, schema=GEOMETRY_SCHEMAS)
    files = _backing(tmp_path)
    changed = _review_file(tmp_path, "r2.json", {**base, "review": {"reviewer": "reviewer", "rationale": "x",
                                                                   "files": files}})
    Path(next(iter(files))).write_text("ATOM changed\n")
    with pytest.raises(ValueError, match="changed"):
        _bound_review(changed, parent_sha=subject, target_sha=target, schema=GEOMETRY_SCHEMAS)


def test_target_frame_full_ecd_review_unchanged(tmp_path):
    from trex.proton.registry import _bound_review
    parent, target = "a" * 64, "b" * 64
    body = {"schema": "trex.full-ecd-geometry-review.v1", "parent_sha256": parent,
            "target_profile_sha256": target, "status": "clear",
            "review": {"reviewer": "op", "rationale": "ok", "files": _backing(tmp_path)}}
    spec = _review_file(tmp_path, "review.json", body)
    assert _bound_review(spec, parent_sha=parent, target_sha=target,
                         schema="trex.full-ecd-geometry-review.v1")["parent_sha256"] == parent
