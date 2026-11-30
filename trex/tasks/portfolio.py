"""Transparent portfolio projections; no changes to canonical strict or SU counts."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from statistics import median

from .contracts import (
    RISK_DIMENSIONS, CandidateEvidenceCard, CorrelatedRisk, ObjectiveCoverage,
    ObjectiveEvidence, PortfolioEntry, PortfolioState, UnresolvedDecision, content_hash,
)
from .metrics import metric_for
from .profiles import Objective, TaskBundle


def evidence_hash(cards: list[CandidateEvidenceCard]) -> str:
    content = [asdict(card) for card in sorted(cards, key=lambda item: item.candidate_id)]
    for candidate in content:
        for observation in candidate["observations"]:
            observation.pop("artifact_path")
        for source in candidate["sources"]:
            source.pop("artifact_path")
    return content_hash(content)


def objective_evidence(card: CandidateEvidenceCard, objective: Objective, bundle: TaskBundle) -> ObjectiveEvidence:
    metric = metric_for(objective.metric)
    values, missing, references = [], [], []
    unsupported = any(set(bundle.states[name].conditions) - set(metric.supported_conditions)
                      for name in objective.states)
    if unsupported:
        return ObjectiveEvidence("unsupported", None, metric.unit, objective.states, ())
    for state_id in objective.states:
        observations = [observation for observation in card.observations
                        if observation.state_id == state_id and observation.metric == objective.metric
                        and observation.protocol_id == bundle.protocol_id
                        and observation.protocol_sha256 == bundle.protocol_sha256
                        and observation.status == "computed"]
        if observations:
            values.append(median(observation.value for observation in observations))
            references.extend(observation.reference_id for observation in observations)
        else:
            missing.append(state_id)
    if missing:
        return ObjectiveEvidence("incomplete", None, metric.unit, tuple(missing), tuple(sorted(set(references))))
    if objective.aggregation == "mean":
        value = sum(values) / len(values)
    else:
        value = min(values) if metric.direction == "maximize" else max(values)
    return ObjectiveEvidence("computed", value, metric.unit, (), tuple(sorted(set(references))))


def build_portfolio(bundle: TaskBundle, cards: list[CandidateEvidenceCard]) -> PortfolioState:
    by_id, by_sequence, excluded, assessed = {}, {}, {}, {}
    for card in sorted(cards, key=lambda item: item.candidate_id):
        if card.candidate_id in by_id:
            raise ValueError(f"Duplicate candidate ID: {card.candidate_id}")
        by_id[card.candidate_id] = card
        if card.sequence_sha256 in by_sequence:
            raise ValueError("Duplicate binder sequence; merge evidence into one candidate card")
        by_sequence[card.sequence_sha256] = card.candidate_id
        for observation in card.observations:
            state = bundle.states.get(observation.state_id)
            if state is None or observation.state_sha256 != state.sha256:
                raise ValueError(f"{card.candidate_id}: evidence belongs to a different target/state profile")
        if any(source["state_id"] not in bundle.states for source in card.sources):
            raise ValueError("Source belongs to an undeclared target state")
        if card.eligibility == "ineligible":
            excluded[card.candidate_id] = "ineligible"
        elif not bundle.min_length <= len(card.sequence) <= bundle.max_length:
            excluded[card.candidate_id] = "length_outside_task_profile"
        else:
            assessed[card.candidate_id] = {objective.name: objective_evidence(card, objective, bundle)
                                           for objective in bundle.objectives}

    def sort_key(candidate_id: str) -> tuple:
        key = []
        for objective in bundle.objectives:
            evidence = assessed[candidate_id][objective.name]
            key.append((evidence.status != "computed",
                        -metric_for(objective.metric).utility(evidence.value) if evidence.value is not None else 0))
        return (*key, candidate_id)

    selected, backups, lineage_counts, risk_counts = [], [], Counter(), Counter()
    for candidate_id in sorted(assessed, key=sort_key):
        card = by_id[candidate_id]
        cap_reached = (bundle.max_per_lineage is not None and card.lineage_id is not None
                       and lineage_counts[card.lineage_id] >= bundle.max_per_lineage)
        risk_groups = {(risk.dimension, risk.group) for risk in card.risks}
        cap_reached = cap_reached or any(
            dimension in bundle.risk_caps and risk_counts[(dimension, group)] >= bundle.risk_caps[dimension]
            for dimension, group in risk_groups
        )
        if len(selected) < bundle.portfolio_size and not cap_reached:
            selected.append(candidate_id)
            if card.lineage_id is not None:
                lineage_counts[card.lineage_id] += 1
            risk_counts.update(risk_groups)
        else:
            backups.append(candidate_id)

    def entry(candidate_id: str, rank: int) -> PortfolioEntry:
        complete = all(assessed[candidate_id][objective.name].status == "computed"
                       for objective in bundle.objectives if objective.required)
        card = by_id[candidate_id]
        return PortfolioEntry(candidate_id, card.sequence_sha256, rank,
                              "ready_for_review" if complete and card.eligibility == "eligible" else "provisional",
                              complete, card.eligibility, assessed[candidate_id])

    ranked = tuple(entry(candidate_id, rank) for rank, candidate_id in enumerate(selected, 1))
    backup_entries = tuple(entry(candidate_id, rank) for rank, candidate_id in enumerate(backups, len(selected) + 1))
    coverage = {
        objective.name: ObjectiveCoverage(
            len(selected),
            sum(assessed[candidate_id][objective.name].status == "computed" for candidate_id in selected),
            sum(assessed[candidate_id][objective.name].status == "incomplete" for candidate_id in selected),
            sum(assessed[candidate_id][objective.name].status == "unsupported" for candidate_id in selected),
        ) for objective in bundle.objectives
    }
    risk_members, risk_refs, missing_risk_dimensions = defaultdict(set), defaultdict(set), {}
    for candidate_id in selected:
        card = by_id[candidate_id]
        for risk in card.risks:
            risk_members[(risk.dimension, risk.group)].add(candidate_id)
            risk_refs[(risk.dimension, risk.group)].update(risk.evidence_refs)
        missing_risk_dimensions[candidate_id] = tuple(sorted(set(RISK_DIMENSIONS) - {risk.dimension for risk in card.risks}))
    risks = tuple(CorrelatedRisk(dimension, group, tuple(sorted(members)),
                                tuple(sorted(risk_refs[(dimension, group)])))
                  for (dimension, group), members in sorted(risk_members.items()) if len(members) > 1)
    unresolved = tuple(
        UnresolvedDecision(candidate_id, objective.name, assessed[candidate_id][objective.name].missing_states,
                           "selected_vs_backup" if candidate_id in selected else "backup_vs_selected",
                           tuple(backups[:1] if candidate_id in selected else selected[-1:]))
        for candidate_id in selected + backups
        for objective in bundle.objectives
        if assessed[candidate_id][objective.name].status != "computed"
    )
    return PortfolioState(bundle.sha256,
                          evidence_hash(cards),
                          ranked, backup_entries, coverage, risks, unresolved, excluded, missing_risk_dimensions)


def prefix_report(state: PortfolioState, prefix_sizes: tuple[int, ...]) -> dict:
    reports = {}
    for size in prefix_sizes:
        if type(size) is not int or size <= 0:
            raise ValueError("Prefix lengths must be positive integers")
        entries = state.ranked[:size]
        identities = {entry.candidate_id for entry in entries}
        reports[str(size)] = {
            "available": len(entries) == size,
            "rank_consistent": [entry.rank for entry in entries] == list(range(1, len(entries) + 1)),
            "unique_sequences": len({entry.sequence_sha256 for entry in entries}) == len(entries),
            "eligibility_unresolved": [entry.candidate_id for entry in entries if entry.eligibility != "eligible"],
            "incomplete_computations": [entry.candidate_id for entry in entries if not entry.required_computations_complete],
            "shared_risks": [{"dimension": risk.dimension, "group": risk.group,
                              "members": sorted(identities.intersection(risk.members))}
                             for risk in state.correlated_risks if len(identities.intersection(risk.members)) > 1],
            "is_full_submission_validation": False,
        }
    return {"snapshot_id": state.snapshot_id, "prefixes": reports}


def selection_sensitivity(bundle: TaskBundle, cards: list[CandidateEvidenceCard]) -> dict:
    baseline = build_portfolio(bundle, cards)
    original = [entry.candidate_id for entry in baseline.ranked]
    scenarios = []
    for objective in bundle.objectives:
        alternatives = (objective,) + tuple(item for item in bundle.objectives if item != objective)
        candidate = build_portfolio(replace(bundle, objectives=alternatives), cards)
        ranked = [entry.candidate_id for entry in candidate.ranked]
        scenarios.append({"first_objective": objective.name, "ranked": ranked,
                          "replacements": sorted(set(ranked) - set(original)), "order_changed": ranked != original})
    return {"schema": "trex.portfolio-comparison.v1", "snapshot_id": baseline.snapshot_id,
            "baseline": original, "priority_scenarios": scenarios,
            "review_required": any(scenario["order_changed"] for scenario in scenarios),
            "interpretation": "Preference sensitivity, not calibrated utility or independent biological evidence."}
