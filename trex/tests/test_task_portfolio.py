"""CPU-only task contracts; these tests do not establish biological efficacy."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from trex.archive import Archive
from trex.cli import main
from trex.schemas import ResultRecord
from trex.tasks.contracts import (
    CandidateEvidenceCard, Consequence, DecisionOutcome, DecisionRequest,
    Observation, RiskTag, TaskEvent,
)
from trex.tasks.decisions import AdmissionBudget, admit_requests, decision_outcome
from trex.tasks.evidence import cards_from_archive, load_cards
from trex.tasks.export import export_portfolio
from trex.tasks.journal import record_event
from trex.tasks.metrics import metric_for
from trex.tasks.portfolio import build_portfolio, prefix_report
from trex.tasks.profiles import SCHEMA, digest, load_bundle


from trex.tests.fixtures.task_portfolio import PROTOCOL_HASH, write_bundle, review_for  # noqa: F401


def card(bundle, name="C1", binder="KG", values=None, **changes):
    values = {"state_a": 0.2} if values is None else values
    observations = tuple(Observation(
        f"result:{name}:{state_id}", digest(binder), state_id, bundle.states[state_id].sha256,
        "af2.ipae", bundle.protocol_id, bundle.protocol_sha256, "computed", value,
        metric_for("af2.ipae").unit,
    ) for state_id, value in values.items())
    return CandidateEvidenceCard(name, binder, digest(binder), observations, **changes)


def request(bundle, state, **changes):
    values = dict(based_on_snapshot=state.snapshot_id, bundle_sha256=bundle.sha256,
                  action="evaluate", question="Can the provisional candidate remain selected?",
                  candidate_id="C1", objective_id="paired", state_ids=("state_b",),
                  uncertainty="Second-state interface evidence is missing",
                  possible_results=(
                      Consequence("supportive", "Comparable same-protocol evidence supports inclusion", "reconsider"),
                      Consequence("unfavorable", "Poor second-state plausibility favors the alternative", "replace", "C2"),
                      Consequence("inconclusive", "No interpretable additional evidence", "retain")),
                  cost_gpu_hours=1.0, cost_source="operator upper-bound estimate",
                  wall_seconds_bound=60, queue_seconds_bound=30, capability_id="fixture-evaluator")
    values.update(changes)
    return DecisionRequest(**values)


def budget(**changes):
    now = datetime(2026, 10, 2, tzinfo=timezone.utc)
    values = dict(total_gpu_hours=10, spent_gpu_hours=2, committed_gpu_hours=1,
                  protected_gpu_hours=3, now=now, deadline=now + timedelta(minutes=10))
    values.update(changes)
    return AdmissionBudget(**values)


def test_generic_profile_has_no_required_campaign_or_species_fields(tmp_path):
    bundle = write_bundle(tmp_path, paired=False)
    view = bundle.prompt_view()
    assert bundle.submission is None and bundle.prefix_sizes == ()
    assert all(token not in json.dumps(view).lower() for token in ("mouse", "histidine", "track"))
    assert bundle.capability_report()[0]["status"] == "supported"


def test_profile_switch_changes_selection_not_only_explanation(tmp_path):
    bundle = write_bundle(tmp_path, size=1)
    cards = [card(bundle, values={"state_a": .1, "state_b": .8}),
             card(bundle, "C2", "KA", {"state_a": .3, "state_b": .2})]
    first = build_portfolio(bundle, cards)
    task_path = bundle.path.parent / "task.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["objectives"].reverse()
    task_path.write_text(yaml.safe_dump(task))
    changed = load_bundle(bundle.path)
    second = build_portfolio(changed, cards)
    assert first.ranked[0].candidate_id == "C1"
    assert second.ranked[0].candidate_id == "C2"
    assert first.snapshot_id != second.snapshot_id
    with pytest.raises(ValueError, match="changed"):
        load_bundle(bundle.path, expected_sha256=bundle.sha256)


def test_unknown_fields_duplicate_yaml_and_bad_protocol_fail(tmp_path):
    bundle = write_bundle(tmp_path)
    task_path = bundle.path.parent / "task.yaml"
    original = task_path.read_text()
    task_path.write_text(original + "protocol_id: duplicate\n")
    with pytest.raises(ValueError, match="unique"):
        load_bundle(bundle.path)
    task_path.write_text(original + "invented_native_loss: 1\n")
    with pytest.raises(ValueError, match="unknown"):
        load_bundle(bundle.path)
    task_path.write_text(original.replace(PROTOCOL_HASH, "unversioned"))
    with pytest.raises(ValueError, match="SHA256"):
        load_bundle(bundle.path)


def test_unsupported_conditions_are_not_fabricated_scores(tmp_path):
    bundle = write_bundle(tmp_path)
    target_path = bundle.path.parent / "target.yaml"
    target = yaml.safe_load(target_path.read_text())
    target["states"]["state_b"]["conditions"] = {"ph": 6.5}
    target_path.write_text(yaml.safe_dump(target))
    with pytest.raises(ValueError, match="Unsupported required"):
        load_bundle(bundle.path)
    task_path = bundle.path.parent / "task.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["objectives"][1]["required"] = False
    task_path.write_text(yaml.safe_dump(task))
    advisory = load_bundle(bundle.path)
    state = build_portfolio(advisory, [card(advisory)])
    assert state.ranked[0].objectives["paired"].status == "unsupported"
    assert state.ranked[0].objectives["paired"].value is None


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -0.1, 1.1])
def test_metric_units_and_values_fail_closed(tmp_path, bad):
    bundle = write_bundle(tmp_path)
    with pytest.raises(ValueError):
        card(bundle, values={"state_a": bad})


def test_candidate_sequence_state_and_protocol_joins(tmp_path):
    bundle = write_bundle(tmp_path)
    original = card(bundle)
    with pytest.raises(ValueError, match="different binder"):
        replace(original, observations=(replace(original.observations[0], sequence_sha256="a" * 64),))
    with pytest.raises(ValueError, match="different target/state"):
        build_portfolio(bundle, [replace(original, observations=(replace(original.observations[0], state_sha256="a" * 64),))])
    incompatible = replace(original, observations=(replace(original.observations[0], protocol_sha256="a" * 64),))
    result = build_portfolio(bundle, [incompatible])
    assert result.ranked[0].objectives["primary"].value is None
    assert not result.ranked[0].required_computations_complete


def test_failure_and_unknown_never_become_zero_or_success(tmp_path):
    bundle = write_bundle(tmp_path)
    original = card(bundle)
    failed = replace(original.observations[0], status="failed", value=None, reason="worker timeout")
    result = build_portfolio(bundle, [replace(original, observations=(failed,))])
    assert result.coverage["primary"].computed_count == 0
    assert result.ranked[0].objectives["primary"].value is None
    assert result.ranked[0].inclusion_status == "provisional"
    with pytest.raises(ValueError, match="null"):
        replace(failed, value=0)


def test_same_sequence_pairing_worst_state_and_input_order_stability(tmp_path):
    bundle = write_bundle(tmp_path)
    cards = [card(bundle, values={"state_a": .1, "state_b": .7}), card(bundle, "C2", "KA")]
    first = build_portfolio(bundle, cards)
    assert first.ranked[0].objectives["paired"].value == .7
    assert first.snapshot_id == build_portfolio(bundle, list(reversed(cards))).snapshot_id
    with pytest.raises(ValueError, match="Duplicate binder sequence"):
        build_portfolio(bundle, [cards[0], replace(cards[0], candidate_id="alias")])


def test_no_strict_su_gate_and_risk_caps_not_method_quotas(tmp_path):
    bundle = write_bundle(tmp_path, paired=False, risk_caps={"mechanism": 1})
    shared = RiskTag("mechanism", "hypothesis_a", ("review:mechanism",))
    cards = [card(bundle, values={"state_a": .1}, canonical_strict=False, risks=(shared,)),
             card(bundle, "C2", "KA", {"state_a": .2}, risks=(shared,)),
             card(bundle, "C3", "KR", {"state_a": .3})]
    result = build_portfolio(bundle, cards)
    assert [entry.candidate_id for entry in result.ranked] == ["C1", "C3"]
    assert result.backups[0].candidate_id == "C2"
    assert "mechanism" in result.missing_risk_dimensions["C3"]
    uncapped = build_portfolio(replace(bundle, risk_caps={}), cards)
    assert uncapped.correlated_risks[0].members == ("C1", "C2")
    assert "not_estimated_correlation" in uncapped.correlated_risks[0].interpretation


def test_partial_portfolio_records_decision_boundaries(tmp_path):
    bundle = write_bundle(tmp_path, size=1)
    result = build_portfolio(bundle, [card(bundle), card(bundle, "C2", "KA", {"state_a": .3})])
    decision = result.unresolved_decisions[0]
    assert decision.candidate_id == "C1" and decision.missing_states == ("state_b",)
    assert decision.alternative_candidate_ids == ("C2",)
    assert result.coverage["paired"].experimental_status == "unmeasured"


def test_admission_has_zero_su_requirement_and_no_execution_authority(tmp_path):
    bundle = write_bundle(tmp_path)
    state = build_portfolio(bundle, [card(bundle), card(bundle, "C2", "KA")])
    proposal = request(bundle, state)
    report = admit_requests(bundle, state, [proposal, proposal], budget(), available_capabilities={"fixture-evaluator"})
    assert report["decisions"][0]["accepted_for_review"]
    assert report["decisions"][1]["reasons"] == ["duplicate_or_pending_work"]
    assert report["reserved_gpu_hours"] == 1
    assert report["execution_authorized"] is False


@pytest.mark.parametrize("problem", ["stale", "budget", "deadline", "pending", "capability", "alternative", "retain"])
def test_decision_admission_guards(tmp_path, problem):
    bundle = write_bundle(tmp_path)
    state = build_portfolio(bundle, [card(bundle), card(bundle, "C2", "KA")])
    proposal, allocation = request(bundle, state), budget()
    pending, available = set(), {"fixture-evaluator"}
    if problem == "stale":
        proposal = replace(proposal, based_on_snapshot="a" * 64)
    elif problem == "budget":
        proposal = replace(proposal, cost_gpu_hours=5)
    elif problem == "deadline":
        allocation = replace(allocation, deadline=allocation.now + timedelta(seconds=30))
    elif problem == "pending":
        pending = {proposal.work_key}
    elif problem == "capability":
        available = set()
    elif problem == "alternative":
        proposal = replace(proposal, possible_results=tuple(replace(result, alternative_candidate_id="absent")
                                                            for result in proposal.possible_results))
    else:
        proposal = replace(proposal, possible_results=tuple(replace(result, action="retain") for result in proposal.possible_results))
    report = admit_requests(bundle, state, [proposal], allocation, available_capabilities=available, pending_work_keys=pending)
    assert not report["decisions"][0]["accepted_for_review"]
    assert report["reserved_gpu_hours"] == 0


def test_deadline_estimates_include_prior_admitted_work(tmp_path):
    bundle = write_bundle(tmp_path)
    state = build_portfolio(bundle, [card(bundle), card(bundle, "C2", "KA")])
    first = request(bundle, state)
    second = replace(first, candidate_id="C2")
    allocation = budget()
    allocation = replace(allocation, deadline=allocation.now + timedelta(seconds=120))
    report = admit_requests(bundle, state, [first, second], allocation, available_capabilities={"fixture-evaluator"})
    assert report["decisions"][0]["accepted_for_review"]
    assert "deadline" in report["decisions"][1]["reasons"]


def test_execution_failure_and_no_rank_change_are_separate(tmp_path):
    bundle = write_bundle(tmp_path)
    cards = [card(bundle), card(bundle, "C2", "KA")]
    before = build_portfolio(bundle, cards)
    proposal = request(bundle, before)
    failed = decision_outcome(proposal, before, before, execution_status="failed", interpretation="not_assessed",
                              evidence_refs=(), rationale="The worker failed; no biological inference")
    assert failed.decision_changed is False
    with pytest.raises(ValueError, match="not biological"):
        replace(failed, interpretation="unfavorable")
    after_cards = [card(bundle, values={"state_a": .2, "state_b": .3}), cards[1]]
    after = build_portfolio(bundle, after_cards)
    supported = decision_outcome(proposal, before, after, execution_status="completed", interpretation="supportive",
                                 evidence_refs=("result:C1:state_b",), rationale="Observed evidence supports retaining the candidate",
                                 after_cards=after_cards)
    assert supported.decision_changed is False
    with pytest.raises(ValueError, match="does not match"):
        decision_outcome(proposal, before, after, execution_status="completed", interpretation="supportive",
                         evidence_refs=("result:C2:state_a",), rationale="Unrelated evidence", after_cards=after_cards)


def test_stop_and_generation_are_not_forced_to_have_existing_candidates(tmp_path):
    bundle = write_bundle(tmp_path)
    state = build_portfolio(bundle, [])
    for action in ("stop", "generate"):
        proposal = request(bundle, state, action=action, candidate_id=None, objective_id=None,
                           state_ids=(), possible_results=(), cost_gpu_hours=0 if action == "stop" else 1)
        result = admit_requests(bundle, state, [proposal], budget(), available_capabilities={"fixture-evaluator"})
        assert result["decisions"][0]["accepted_for_review"]


def test_journal_is_idempotent_and_does_not_write_success_records(tmp_path):
    from trex.archive_schema import archive_layout
    bundle = write_bundle(tmp_path)
    state = build_portfolio(bundle, [card(bundle)])
    root = tmp_path / "journal"
    first = record_event(root, bundle.sha256, "portfolio", state)
    assert record_event(root, bundle.sha256, "portfolio", state) == first
    assert len(list(Archive(root).iter_records(TaskEvent))) == 1
    assert not (root / "result_records.jsonl").exists()
    assert list(Archive(root).iter_records(ResultRecord)) == []
    stream = next(stream for stream in archive_layout()["streams"] if stream["file_name"] == "task_events.jsonl")
    assert stream["primary_key"] == ["event_id"]
    assert stream["join_keys"] == ["bundle_sha256"]


def test_export_uses_one_master_and_separate_prefix_and_count_checks(tmp_path):
    submission = {"min_designs": 2, "max_designs": 3, "molecule_class": "protein",
                  "rules_source": "fixture only", "prefix_sizes": [1, 2]}
    bundle = write_bundle(tmp_path, paired=False, submission=submission)
    cards = [card(bundle), card(bundle, "C2", "KA", {"state_a": .3})]
    from trex.tests.fixtures.evidence_methods import pdb_file
    for index, candidate in enumerate(cards):
        structure = pdb_file(tmp_path / f"candidate_{index}.pdb")
        if candidate.sequence == "KA":
            structure.write_text(structure.read_text().replace("GLY B", "ALA B"))
        cards[index] = replace(candidate, observations=tuple(replace(observation,
            artifact_path=str(structure), artifact_sha256=digest(structure.read_bytes()))
            for observation in candidate.observations))
    state = build_portfolio(bundle, cards)
    report = prefix_report(state, (1,))
    assert report["prefixes"]["1"]["available"]
    assert not report["prefixes"]["1"]["is_full_submission_validation"]
    exported = export_portfolio(bundle, state, cards, review_for(state), tmp_path / "export")
    assert exported["full_submission_valid"]
    assert len(list((tmp_path / "export").glob("*.csv"))) == 1
    with (tmp_path / "export" / "portfolio.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["name"] for row in rows] == [entry.candidate_id for entry in state.ranked]
    small = build_portfolio(bundle, cards[:1])
    with pytest.raises(ValueError, match="Full submission count"):
        export_portfolio(bundle, small, cards[:1], review_for(small), tmp_path / "bad_export")


def test_export_refuses_stale_review_unapproved_missing_and_changed_artifact(tmp_path):
    bundle = write_bundle(tmp_path)
    original = card(bundle)
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("fixture")
    original = replace(original, observations=(replace(original.observations[0], artifact_path=str(artifact),
                                                        artifact_sha256=digest(artifact.read_bytes())),))
    state = build_portfolio(bundle, [original])
    review = review_for(state)
    with pytest.raises(ValueError, match="exact current"):
        export_portfolio(bundle, state, [original], {**review, "snapshot_id": "old"}, tmp_path / "wrong")
    review["candidates"]["C1"]["accept_incomplete"] = False
    with pytest.raises(ValueError, match="incomplete evidence"):
        export_portfolio(bundle, state, [original], review, tmp_path / "wrong")
    review["candidates"]["C1"]["accept_incomplete"] = True
    artifact.write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        export_portfolio(bundle, state, [original], review, tmp_path / "wrong")


def test_archive_projection_verifies_artifact_and_does_not_change_source(tmp_path):
    from trex.tests.fixtures.evidence_methods import pdb_file, record

    bundle = write_bundle(tmp_path, paired=False)
    structure = pdb_file(tmp_path / "complex.pdb")
    row = record("observed", target_id="toy_a", metrics={"iPAE": .2},
                 bins={"scoring_protocol_status": "verified", "scoring_protocol_id": bundle.protocol_id,
                       "scoring_protocol_sha256": bundle.protocol_sha256},
                 artifacts={"pdb_path": str(structure), "pdb_sha256": digest(structure.read_bytes())})
    root = tmp_path / "archive"
    Archive(root).append(row)
    source_before = (root / "result_records.jsonl").read_bytes()
    cards, report = cards_from_archive(bundle, root)
    assert len(cards) == 1 and cards[0].observations[0].value == .2
    assert cards[0].eligibility == "unknown"
    assert report["spent_gpu_hours"] == .1
    assert (root / "result_records.jsonl").read_bytes() == source_before
    structure.write_text(structure.read_text() + "\n")
    from trex.tasks.evidence import ArtifactIntegrityError
    with pytest.raises(ArtifactIntegrityError, match="hash mismatch"):
        cards_from_archive(bundle, root)


def test_cli_end_to_end_review_export_and_snapshot_tamper(tmp_path, capsys):
    bundle = write_bundle(tmp_path, paired=False)
    cards = [card(bundle), card(bundle, "C2", "KA", {"state_a": .3})]
    cards_path = tmp_path / "cards.json"
    cards_path.write_text(json.dumps([asdict(item) for item in cards]))
    snapshot = tmp_path / "snapshot.json"
    assert main(["task", "validate", str(bundle.path)]) == 0
    assert main(["task", "build", str(bundle.path), "--cards", str(cards_path), "--output", str(snapshot)]) == 0
    assert main(["task", "inspect", str(bundle.path), str(snapshot), "--candidate", "C1"]) == 0
    review_path = tmp_path / "review.json"
    assert main(["task", "review-template", str(bundle.path), str(snapshot), "--output", str(review_path)]) == 0
    assert main(["task", "export", str(bundle.path), str(snapshot), "--review", str(review_path),
                 "--output", str(tmp_path / "export")]) == 2
    review_path.write_text(json.dumps(review_for(build_portfolio(bundle, cards))))
    assert main(["task", "export", str(bundle.path), str(snapshot), "--review", str(review_path),
                 "--output", str(tmp_path / "export")]) == 0
    payload = json.loads(snapshot.read_text())
    payload["portfolio"]["ranked"].reverse()
    snapshot.write_text(json.dumps(payload))
    assert main(["task", "inspect", str(bundle.path), str(snapshot)]) == 2


def test_cli_init_noncampaign_and_refuses_overwrite(tmp_path):
    fasta = tmp_path / "target.fasta"
    fasta.write_text(">toy\nAHH\n")
    args = ["task", "init", str(tmp_path / "new"), "--target-id", "toy", "--sequence-file", str(fasta),
            "--protocol-id", "fixture_v1", "--protocol-sha256", PROTOCOL_HASH]
    assert main(args) == 0
    assert load_bundle(tmp_path / "new" / "bundle.yaml").submission is None
    assert main(args) == 2


def test_stop_is_available_after_budget_and_deadline_are_exhausted(tmp_path):
    bundle = write_bundle(tmp_path)
    state = build_portfolio(bundle, [])
    stop = request(bundle, state, action="stop", candidate_id=None, objective_id=None,
                   state_ids=(), possible_results=(), cost_gpu_hours=0)
    allocation = budget(spent_gpu_hours=20)
    allocation = replace(allocation, deadline=allocation.now - timedelta(hours=1))
    report = admit_requests(bundle, state, [stop], allocation, available_capabilities=set())
    assert report["decisions"][0]["accepted_for_review"]


def test_export_stages_artifacts_and_preserves_semantic_snapshot(tmp_path):
    bundle = write_bundle(tmp_path, paired=False)
    original = card(bundle)
    artifact = tmp_path / "model.pdb"
    artifact.write_text("fixture model")
    original = replace(original, observations=(replace(original.observations[0], artifact_path=str(artifact),
                                                        artifact_sha256=digest(artifact.read_bytes())),))
    state = build_portfolio(bundle, [original])
    destination = tmp_path / "package"
    export_portfolio(bundle, state, [original], review_for(state), destination)
    exported = load_cards(destination / "evidence_cards.json")
    assert exported[0].observations[0].artifact_path != str(artifact)
    assert build_portfolio(bundle, exported).snapshot_id == state.snapshot_id
    assert (destination / "COMPLETE.json").exists()
    assert len(list((destination / "artifacts").glob("*.pdb"))) == 1


@pytest.mark.parametrize("field", ["observations", "risks", "eligibility_refs"])
def test_evidence_arrays_do_not_accept_strings(tmp_path, field):
    bundle = write_bundle(tmp_path)
    payload = asdict(card(bundle))
    payload[field] = "not an array"
    with pytest.raises(ValueError, match="array"):
        CandidateEvidenceCard.from_dict(payload)


def test_more_than_two_arbitrary_states(tmp_path):
    bundle = write_bundle(tmp_path)
    target_path = bundle.path.parent / "target.yaml"
    target = yaml.safe_load(target_path.read_text())
    target["states"]["third"] = {"target_id": "toy_c", "sequence": "AAA"}
    target_path.write_text(yaml.safe_dump(target))
    task_path = bundle.path.parent / "task.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["objectives"][1]["states"].append("third")
    task_path.write_text(yaml.safe_dump(task))
    expanded = load_bundle(bundle.path)
    state = build_portfolio(expanded, [card(expanded, values={"state_a": .1, "state_b": .2, "third": .6})])
    assert state.ranked[0].objectives["paired"].value == .6


def test_cli_admission_and_outcome_roundtrip(tmp_path):
    bundle = write_bundle(tmp_path)
    before_cards = [card(bundle), card(bundle, "C2", "KA")]
    after_cards = [card(bundle, values={"state_a": .2, "state_b": .3}), before_cards[1]]
    snapshots = []
    for index, cards in enumerate((before_cards, after_cards)):
        card_path = tmp_path / f"cards_{index}.json"
        snapshot = tmp_path / f"snapshot_{index}.json"
        card_path.write_text(json.dumps([asdict(candidate) for candidate in cards]))
        assert main(["task", "build", str(bundle.path), "--cards", str(card_path), "--output", str(snapshot)]) == 0
        snapshots.append(snapshot)
    proposal = request(bundle, build_portfolio(bundle, before_cards))
    requests_path, request_path, budget_path = tmp_path / "requests.json", tmp_path / "request.json", tmp_path / "budget.json"
    requests_path.write_text(json.dumps([asdict(proposal)]))
    request_path.write_text(json.dumps(asdict(proposal)))
    allocation = asdict(budget())
    allocation["now"], allocation["deadline"] = allocation["now"].isoformat(), allocation["deadline"].isoformat()
    allocation["available_capabilities"] = ["fixture-evaluator"]
    budget_path.write_text(json.dumps(allocation))
    journal = tmp_path / "journal"
    assert main(["task", "admit", str(bundle.path), str(snapshots[0]), "--requests", str(requests_path),
                 "--budget", str(budget_path), "--output", str(tmp_path / "admission.json"), "--journal", str(journal)]) == 0
    assert main(["task", "record-outcome", str(bundle.path), *(str(path) for path in snapshots),
                 "--request", str(request_path), "--execution-status", "completed", "--interpretation", "supportive",
                 "--evidence-ref", "result:C1:state_b", "--rationale", "Additional state supports retained ranking",
                 "--journal", str(journal)]) == 0
    events = list(Archive(journal).iter_records(TaskEvent))
    assert {event.kind for event in events} == {"request", "admission", "outcome"}
