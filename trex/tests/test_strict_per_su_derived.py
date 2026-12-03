"""Ratios are derived from archived counts, never independently stored."""
from dataclasses import fields, replace
import json
import pytest
from trex import planner, supervisor
from trex.archive import Archive
from trex.evidence.counts import strict_per_su
from trex.execution import campaign_runtime as runtime
from trex.live_tick import _archived_evidence
from trex.schemas import EvidenceSummary, to_jsonable
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("strict,su,expected", [(120, 10, 12.), (0, 10, 0.), (120, 0, None), (0, 0, None)])
def test_count_owned_ratio_reaches_roles_and_original_snapshot_after_reopen(
        ready_current_campaign, role, strict, su, expected):
    adapter, evidence, hypothesis, candidate = ready_current_campaign
    evidence = replace(evidence, strict_count=strict, run_su_count=su)
    evidence = runtime.project_evidence(adapter, evidence, actions=[candidate],
        classified_results=[], spawning_actions={}, slots=1)
    adapter.archive.append(_archived_evidence(evidence))
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, [to_jsonable(hypothesis)], []))
    else:
        body = json.loads(supervisor.build_user_prompt(evidence, [hypothesis], [candidate]))
    assert body["evidence"]["strict_per_su_total"] == expected
    original = runtime.load_snapshot(adapter, evidence.task_context["snapshot_id"]).resolve(
        runtime.RecordRef(**evidence.task_context["summary_ref"]))
    assert original["strict_count"] == strict
    assert original["run_su_count"] == su
    assert "strict_per_su_total" not in original
    restored, = Archive(adapter.archive.root).iter_records(EvidenceSummary)
    assert strict_per_su(restored.strict_count, restored.run_su_count) == expected
    assert "strict_per_su_total" not in to_jsonable(restored)
    assert "strict_per_su_total" not in {field.name for field in fields(EvidenceSummary)}
    if expected is None:
        assert "strict_per_SU_total=" not in planner.evidence_tldr(restored)
    else:
        assert f"strict_per_SU_total={expected:.3g}" in planner.evidence_tldr(restored)
    # Changing the actual count changes the interpretation; no cached ratio survives.
    updated = replace(restored, run_su_count=20)
    assert planner.build_evidence_for_prompt(updated)["strict_per_su_total"] == strict / 20
    with pytest.raises(TypeError):
        replace(restored, strict_per_su_total=999.)
