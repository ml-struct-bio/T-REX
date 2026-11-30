"""One reviewed master ranking and prefix checks, never independently sorted CSVs."""

from __future__ import annotations

import csv
import io
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from .contracts import CandidateEvidenceCard, PortfolioState
from .portfolio import build_portfolio, prefix_report
from .profiles import TaskBundle, digest, mapping, read_yaml, text


def export_portfolio(bundle: TaskBundle, state: PortfolioState, cards: list[CandidateEvidenceCard],
                     review: dict, destination: Path | str, *, draft: bool = False) -> dict:
    if build_portfolio(bundle, cards).snapshot_id != state.snapshot_id:
        raise ValueError("Portfolio/cards/profile changed; rebuild and repeat researcher review")
    mapping(review, {"schema", "snapshot_id", "reviewer", "candidates"}, "review")
    if review.get("schema") != "trex.portfolio-review.v1" or review.get("snapshot_id") != state.snapshot_id:
        raise ValueError("Review must bind the exact current portfolio snapshot")
    if not draft:
        text(review.get("reviewer"), "review.reviewer")
    approvals = review.get("candidates")
    if not isinstance(approvals, dict):
        raise ValueError("review.candidates must map candidate IDs to review decisions")
    if not state.ranked:
        raise ValueError("Cannot export an empty portfolio")
    if bundle.submission is not None and not draft:
        if not bundle.submission["min_designs"] <= len(state.ranked) <= bundle.submission["max_designs"]:
            raise ValueError("Full submission count does not meet the active submission profile")
    by_id = {card.candidate_id: card for card in cards}
    selected = []
    for entry in state.ranked:
        approval = mapping(approvals.get(entry.candidate_id),
                           {"sequence_sha256", "approved", "eligible", "accept_incomplete", "rationale",
                            "structural_risk_rationale"}, "approval")
        if (approval.get("sequence_sha256") != entry.sequence_sha256
                or (not draft and (approval.get("approved") is not True or approval.get("eligible") is not True))):
            raise ValueError(f"{entry.candidate_id}: missing sequence-bound eligibility approval")
        if not draft:
            text(approval.get("rationale"), "approval.rationale")
        if not draft and not entry.required_computations_complete and approval.get("accept_incomplete") is not True:
            raise ValueError(f"{entry.candidate_id}: incomplete evidence needs explicit acknowledgment")
        card = by_id[entry.candidate_id]
        if card.canonical_strict is False and not draft:
            text(approval.get("structural_risk_rationale"), "approval.structural_risk_rationale")
        artifacts = [source for source in card.sources] + [asdict(observation) for observation in card.observations
                                                          if observation.artifact_path is not None]
        if bundle.submission is not None and not artifacts:
            raise ValueError(f"{entry.candidate_id}: a submission needs a verified structure artifact")
        for artifact in artifacts:
            if digest(Path(artifact["artifact_path"]).read_bytes()) != artifact["artifact_sha256"]:
                raise ValueError(f"{entry.candidate_id}: source artifact changed since assessment")
            if bundle.submission is not None:
                from ..methods.contracts import complex_identity
                complex_identity(artifact["artifact_path"], bundle.states[artifact["state_id"]].target_sequence, card.sequence)
        for observation in card.observations:
            if observation.artifact_path is not None:
                if digest(Path(observation.artifact_path).read_bytes()) != observation.artifact_sha256:
                    raise ValueError(f"{entry.candidate_id}: evidence artifact changed since assessment")
        selected.append(card)
    report = prefix_report(state, bundle.prefix_sizes)
    for prefix in report["prefixes"].values():
        if not draft and not all(prefix[key] for key in ("available", "rank_consistent", "unique_sequences")):
            raise ValueError("A requested prefix scenario is unavailable or inconsistent")
        prefix["eligibility_unresolved_before_review"] = prefix.pop("eligibility_unresolved")
        prefix["researcher_eligibility_review_complete"] = not draft
    report["full_submission_valid"] = bundle.submission is not None and not draft
    report["researcher_review_complete"] = not draft
    report["draft_valid"] = True
    report["experimental_validation_claimed"] = False
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["name", "sequence", "molecule_class"])
    for card in selected:
        writer.writerow([card.candidate_id, card.sequence, "protein"])
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    artifact_manifest = {}
    exported_cards = [asdict(card) for card in selected]
    for candidate in exported_cards:
        for observation in [*candidate["observations"], *candidate["sources"]]:
            if observation["artifact_path"] is None:
                continue
            source = Path(observation["artifact_path"])
            artifact_hash = observation["artifact_sha256"]
            suffix = source.suffix.lower() if source.suffix.lower() in {".pdb", ".cif", ".mmcif"} else ".bin"
            relative = Path("artifacts") / (artifact_hash + suffix)
            staged = destination / relative
            staged.parent.mkdir(exist_ok=True)
            if not staged.exists():
                shutil.copy2(source, staged)
            if digest(staged.read_bytes()) != artifact_hash:
                raise ValueError("Evidence artifact changed during staging; export is incomplete")
            artifact_manifest[artifact_hash] = {"path": str(relative), "source_path": str(source)}
            observation["artifact_path"] = str(relative)
    contents = {
        "portfolio.csv": output.getvalue(),
        "portfolio_state.json": json.dumps(state.as_dict(), indent=2),
        "prefix_validation.json": json.dumps(report, indent=2),
        "evidence_cards.json": json.dumps(exported_cards, indent=2),
        "artifact_manifest.json": json.dumps(artifact_manifest, indent=2),
        "review.json": json.dumps(review, indent=2),
        "task_profile.json": json.dumps({"bundle_sha256": bundle.sha256, "source_hashes": bundle.source_hashes,
                                        "context": bundle.prompt_view(), "submission": bundle.submission}, indent=2),
    }
    root_profile, _ = read_yaml(bundle.path)
    profile_sources = {}
    for component, expected_hash in bundle.source_hashes.items():
        source = bundle.path if component == "bundle" else bundle.path.parent / root_profile[component]
        raw = source.read_bytes()
        if digest(raw) != expected_hash:
            raise ValueError("Profile changed during export; package is incomplete")
        profile_sources[component] = {"sha256": expected_hash, "yaml": raw.decode()}
    contents["profile_sources.json"] = json.dumps(profile_sources, indent=2)
    for name, content in contents.items():
        (destination / name).write_text(content + ("" if content.endswith("\n") else "\n"))
    manifest = {name: digest((destination / name).read_bytes()) for name in contents}
    (destination / "COMPLETE.json").write_text(json.dumps({"snapshot_id": state.snapshot_id, "files": manifest}, indent=2) + "\n")
    return report
