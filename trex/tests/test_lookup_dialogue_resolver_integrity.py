"""Last-resort packing, lookup-resolver integrity failures and parent-import geometry reviews.

* The last-resort packing step keeps the Planner's shared_native_parameters (action contract).
* An archive/context/snapshot integrity failure inside the lookup resolver ends the role call;
  other resolver errors stay typed lookup refusals.
* A binder-aligned parent import binds the full-target geometry review (subject_sha256); target-frame
  keeps its full-ECD schema; subject, target profile, reviewer/rationale and backing hashes stay enforced.

Synthetic fixtures only; no provider, GPU or network call.
"""
from __future__ import annotations

import copy
from pathlib import Path
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, planner
from trex.execution import campaign_runtime as runtime
from trex.identity import ContextIntegrityError, digest
from trex.llm.base import LLMResponse
from trex.llm.lookup_dialogue import ContextRequestError, chat
from trex.llm.context_packing import REFUSAL_KEY, pack
from trex.tests.fixtures import prompt_growth as growth

SMALL = dict(n_rows=120, n_decisions=10, n_failing=2, n_open=2, n_cards=8, n_groups=2, n_plans=4)
FINAL = {"abstain": True, "confidence": 0.2, "cards": [], "rationale": "decided from the presented context"}


@pytest.fixture
def modern(monkeypatch, tmp_path):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))


def reply(obj, status="verified"):
    return LLMResponse(text=json.dumps(obj), usage={"resolved_model_status": status, "resolved_models": ["fixture"],
                                                    "input_tokens": 1, "output_tokens": 1})


def lookup(context, refs):
    return {"snapshot_id": context["snapshot_id"], "needs_context_refs": refs, "rationale": "need exact evidence"}


def row_ref(name, row):
    return {"archive_id": growth.ARCHIVE, "kind": "result", "local_id": name, "row_sha256": digest(row)}


def planner_chat(context, client, resolver):
    evidence = growth.evidence(context)
    return chat(evidence=evidence, user_payload=planner.build_user_prompt(evidence, growth.active_cards(4), []),
                system_prompt=campaign_contract.system_prompt("planner"), cfg=planner.PlannerCallConfig(),
                create_client=lambda *a, **k: client, parse_json=planner._extract_json, resolver=resolver)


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


# ----------------------------------------------------------------------------- resolver integrity

def test_resolver_integrity_error_ends_the_call(modern):
    context = growth.build_context(**SMALL)
    row = {"value": 1}
    client = MagicMock()
    client.chat.side_effect = [reply(lookup(context, [row_ref("r", row)])), reply(FINAL)]

    def corrupted(refs):
        raise ContextIntegrityError("Context belongs to another archive or changed")

    with pytest.raises(ContextRequestError, match="another archive or changed"):
        planner_chat(context, client, corrupted)
    assert client.chat.call_count == 1


def test_other_resolver_errors_stay_typed_refusals(modern):
    context = growth.build_context(**SMALL)
    row = {"value": 1}
    client = MagicMock()
    client.chat.side_effect = [reply(lookup(context, [row_ref("r", row)])), reply(FINAL)]

    def unknown(refs):
        raise KeyError("unknown ref")

    response, payload = planner_chat(context, client, unknown)
    assert client.chat.call_count == 2
    refusals = json.loads(payload)[REFUSAL_KEY]
    assert refusals[-1]["reason_code"] == "resolver_error"


def test_runtime_binding_failures_are_integrity_errors(tmp_path):
    context = {"archive_id": "archive-a", "snapshot_id": "0" * 64, "x": 1}
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    with pytest.raises(ContextIntegrityError):
        runtime.resolve_context_refs(SimpleNamespace(origin="archive-b"), context, [{"ref": 1}])
    tampered = {**context, "x": 2}
    with pytest.raises(ContextIntegrityError):
        runtime.resolve_context_refs(SimpleNamespace(origin="archive-a"), tampered, [{"ref": 1}])
    # Bound snapshot missing on disk: integrity, not a refusal.
    adapter = SimpleNamespace(origin="archive-a", archive=SimpleNamespace(root=tmp_path))
    ref = {"archive_id": "archive-a", "kind": "result", "local_id": "r", "row_sha256": "1" * 64}
    with pytest.raises(ContextIntegrityError, match="snapshot unreadable"):
        runtime.resolve_context_refs(adapter, context, [ref])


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
