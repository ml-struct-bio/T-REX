"""Explicit, CPU-only task workflow: inspect evidence, review decisions, export."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml

from .contracts import CandidateEvidenceCard, DecisionRequest, sha256
from .decisions import AdmissionBudget, admit_requests, decision_outcome
from .evidence import cards_from_archive, load_cards
from .export import export_portfolio
from .journal import record_event
from .portfolio import build_portfolio, prefix_report, selection_sensitivity
from .pool import pool_archives
from .profiles import SCHEMA, identifier, integer, load_bundle, mapping, sequence, text


def _json(path: Path) -> object:
    return json.loads(path.read_text())


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        output.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _snapshot(bundle, path):
    payload = _json(path)
    mapping(payload, {"schema", "portfolio", "cards", "source", "prefix_report"}, "snapshot")
    if payload.get("schema") != "trex.task-snapshot.v1" or not isinstance(payload.get("cards"), list):
        raise ValueError("Invalid task snapshot")
    try:
        cards = [CandidateEvidenceCard.from_dict(value) for value in payload["cards"]]
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Malformed snapshot cards: {exc}") from exc
    state = build_portfolio(bundle, cards)
    if json.loads(json.dumps(state.as_dict())) != payload.get("portfolio"):
        raise ValueError("Snapshot does not match its cards/current profiles; rebuild before using it")
    return state, cards


def _init(args):
    identifier(args.target_id, "target_id")
    identifier(args.name or args.target_id, "bundle name")
    sha256(args.protocol_sha256, "protocol_sha256")
    text(args.protocol_id, "protocol_id")
    integer(args.size, "portfolio size")
    if args.target_pdb:
        from ..methods.contracts import target_identity
        identity = target_identity(args.target_pdb, args.chain)
        target_sequence = identity["sequence"]
    else:
        lines = args.sequence_file.read_text().splitlines()
        if sum(line.startswith(">") for line in lines) > 1:
            raise ValueError("Supply a single-sequence FASTA file")
        target_sequence = sequence("".join(line.strip() for line in lines if not line.startswith(">")), "target sequence")
    sequence(target_sequence, "target sequence")
    bundle = {"schema": SCHEMA, "name": args.name or args.target_id, "target": "target.yaml", "task": "task.yaml"}
    target = {"primary_state": "primary", "states": {"primary": {"target_id": args.target_id,
               "sequence": target_sequence}}, "priors": []}
    if args.target_pdb:
        target["states"]["primary"]["structure"] = {"path": str(args.target_pdb.resolve()),
            "sha256": identity["sha256"], "chain": identity["chain"], "residue_numbers": identity["residue_numbers"]}
    task = {"protocol_id": args.protocol_id, "protocol_sha256": args.protocol_sha256,
            "objectives": [{"id": "interface_plausibility", "metric": "af2.ipae", "states": ["primary"],
                            "aggregation": "worst", "required": True}],
            "portfolio": {"size": args.size}}
    args.directory.mkdir(parents=True, exist_ok=False)
    for name, payload in (("bundle.yaml", bundle), ("target.yaml", target), ("task.yaml", task)):
        (args.directory / name).write_text(yaml.safe_dump(payload, sort_keys=False))
    loaded = load_bundle(args.directory / "bundle.yaml")
    print(f"Created {loaded.path}\nNo campaign-specific rules or experimental success assumptions are enabled.")
    return 0


def _validate(args):
    bundle = load_bundle(args.bundle)
    print(json.dumps({"bundle_sha256": bundle.sha256, "source_hashes": bundle.source_hashes,
                      "context": bundle.prompt_view(), "runtime_qualified": False}, indent=2))
    return 0


def _build(args):
    bundle = load_bundle(args.bundle)
    if args.archive:
        cards, source = cards_from_archive(bundle, args.archive)
    else:
        cards, source = load_cards(args.cards), {"source_cards": str(args.cards.resolve())}
    state = build_portfolio(bundle, cards)
    payload = {"schema": "trex.task-snapshot.v1", "portfolio": state.as_dict(),
               "cards": [asdict(card) for card in cards], "source": source,
               "prefix_report": prefix_report(state, bundle.prefix_sizes)}
    _write(args.output, payload)
    if args.journal:
        for card in cards:
            record_event(args.journal, bundle.sha256, "candidate_evidence", card)
        record_event(args.journal, bundle.sha256, "portfolio", state)
    print(f"{len(state.ranked)} ranked; {len(state.backups)} backups; {len(state.excluded)} excluded\n{args.output}")
    return 0


def _pool(args):
    payload = pool_archives([(Path(bundle), Path(archive)) for bundle, archive in args.pair])
    _write(args.output, payload)
    print(f"{len(payload['candidates'])} unique sequences indexed across {len(payload['archives'])} archives\n{args.output}")
    return 0


def _inspect(args):
    bundle = load_bundle(args.bundle)
    state, cards = _snapshot(bundle, args.snapshot)
    if args.candidate:
        matches = [asdict(card) for card in cards if card.candidate_id == args.candidate]
        if not matches:
            raise ValueError("Candidate is absent from this snapshot")
        payload = matches[0]
    else:
        payload = state.as_dict()
    print(json.dumps(payload, indent=2))
    return 0


def _compare(args):
    bundle = load_bundle(args.bundle)
    _, cards = _snapshot(bundle, args.snapshot)
    _write(args.output, selection_sensitivity(bundle, cards))
    return 0


def _queue(args):
    from ..archive import Archive
    from .control import load_control
    from .runtime import ledger, snapshot, evaluation_queue
    control = load_control(args.control)
    archive = Archive(args.archive)
    state, _ = snapshot(archive, control, persist=False)
    budget = ledger(archive, control)
    print(json.dumps({"budget": {key: value for key, value in budget.items() if key not in {"rows", "work_keys"}},
                      "evaluation_queue": evaluation_queue(archive, control, state, budget)}, indent=2))
    return 0


def _review_template(args):
    bundle = load_bundle(args.bundle)
    state, _ = _snapshot(bundle, args.snapshot)
    payload = {"schema": "trex.portfolio-review.v1", "snapshot_id": state.snapshot_id, "reviewer": "",
               "candidates": {entry.candidate_id: {"sequence_sha256": entry.sequence_sha256,
                   "approved": False, "eligible": False, "accept_incomplete": False, "rationale": "",
                   "structural_risk_rationale": ""}
                   for entry in state.ranked}}
    _write(args.output, payload)
    print(f"Review template: {args.output}\nNo candidate is approved by default.")
    return 0


def _export(args):
    bundle = load_bundle(args.bundle)
    state, cards = _snapshot(bundle, args.snapshot)
    report = export_portfolio(bundle, state, cards, _json(args.review), args.output, draft=args.draft)
    print(json.dumps(report, indent=2))
    return 0


def _admit(args):
    bundle = load_bundle(args.bundle)
    state, _ = _snapshot(bundle, args.snapshot)
    raw_requests = _json(args.requests)
    if not isinstance(raw_requests, list) or len(raw_requests) > 128:
        raise ValueError("Requests must be an array with at most 128 entries")
    try:
        requests = [DecisionRequest.from_dict(value) for value in raw_requests]
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Malformed decision request: {exc}") from exc
    raw_budget = mapping(_json(args.budget), set(AdmissionBudget.__dataclass_fields__) |
                         {"available_capabilities", "pending_work_keys"}, "budget")
    budget_values = {key: value for key, value in raw_budget.items() if key in AdmissionBudget.__dataclass_fields__}
    for key in ("now", "deadline"):
        if budget_values.get(key) is not None:
            if not isinstance(budget_values[key], str):
                raise ValueError(f"budget.{key} must be an ISO timestamp")
            budget_values[key] = datetime.fromisoformat(budget_values[key].replace("Z", "+00:00"))
    if not isinstance(budget_values.get("now"), datetime):
        raise ValueError("budget.now is required")
    available = raw_budget.get("available_capabilities", [])
    pending = raw_budget.get("pending_work_keys", [])
    for values in (available, pending):
        if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
            raise ValueError("Capabilities and pending work keys must be string lists")
    try:
        budget = AdmissionBudget(**budget_values)
    except TypeError as exc:
        raise ValueError(f"Incomplete admission budget: {exc}") from exc
    report = admit_requests(bundle, state, requests, budget,
                            available_capabilities=set(available), pending_work_keys=set(pending))
    _write(args.output, report)
    if args.journal:
        for request in requests:
            record_event(args.journal, bundle.sha256, "request", request)
        record_event(args.journal, bundle.sha256, "admission", report)
    print(f"Decision review saved: {args.output}\nNo GPU jobs were launched or authorized.")
    return 0


def _outcome(args):
    bundle = load_bundle(args.bundle)
    before, _ = _snapshot(bundle, args.before)
    after, cards = _snapshot(bundle, args.after)
    request = DecisionRequest.from_dict(_json(args.request))
    observed_refs = {observation.reference_id for card in cards for observation in card.observations}
    if args.interpretation != "not_assessed" and not set(args.evidence_ref).issubset(observed_refs):
        raise ValueError("Outcome cites evidence absent from the after snapshot")
    outcome = decision_outcome(request, before, after, execution_status=args.execution_status,
                               interpretation=args.interpretation, evidence_refs=tuple(args.evidence_ref),
                               rationale=args.rationale, after_cards=cards)
    record_event(args.journal, bundle.sha256, "outcome", outcome)
    print(json.dumps(asdict(outcome), indent=2))
    return 0


def add_task_parser(subparsers) -> None:
    parser = subparsers.add_parser("task", help="profile-driven evidence and portfolio review; live execution uses campaign policy")
    commands = parser.add_subparsers(dest="task_command", required=True)
    queue = commands.add_parser("queue", help="inspect evaluation backlog, wait age, throughput and budget")
    queue.add_argument("control", type=Path)
    queue.add_argument("--archive", type=Path, required=True)
    queue.set_defaults(command_handler=_queue)
    init = commands.add_parser("init", help="create a generic single-target bundle without campaign-specific assumptions")
    init.add_argument("directory", type=Path)
    init.add_argument("--target-id", required=True)
    source = init.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence-file", type=Path)
    source.add_argument("--target-pdb", type=Path)
    init.add_argument("--chain", default="A")
    init.add_argument("--name")
    init.add_argument("--protocol-id", required=True)
    init.add_argument("--protocol-sha256", required=True)
    init.add_argument("--size", type=int, default=20)
    init.set_defaults(command_handler=_init)
    validate = commands.add_parser("validate", help="check all referenced profiles, identities and metric capabilities")
    validate.add_argument("bundle", type=Path)
    validate.set_defaults(command_handler=_validate)
    build = commands.add_parser("build", help="build immutable evidence and portfolio snapshot")
    build.add_argument("bundle", type=Path)
    inputs = build.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archive", type=Path)
    inputs.add_argument("--cards", type=Path)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--journal", type=Path)
    build.set_defaults(command_handler=_build)
    pool = commands.add_parser("pool", help="index compatible archives without conflating local result IDs")
    pool.add_argument("--pair", nargs=2, action="append", required=True, metavar=("BUNDLE", "ARCHIVE"))
    pool.add_argument("--output", type=Path, required=True)
    pool.set_defaults(command_handler=_pool)

    for name, handler, help_text in (
        ("inspect", _inspect, "drill down into a frozen portfolio or candidate"),
        ("compare", _compare, "review sensitivity to alternative objective priorities without GPU work"),
        ("review-template", _review_template, "create a sequence-bound researcher review form"),
        ("export", _export, "export one reviewed master CSV and validate its prefixes"),
        ("admit", _admit, "check decision proposals against cost, pending work and deadline"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("bundle", type=Path)
        command.add_argument("snapshot", type=Path)
        command.set_defaults(command_handler=handler)
        if name == "inspect":
            command.add_argument("--candidate")
        else:
            command.add_argument("--output", type=Path, required=True)
        if name == "export":
            command.add_argument("--draft", action="store_true", help="unapproved draft only; never submission-ready")
            command.add_argument("--review", type=Path, required=True)
        if name == "admit":
            command.add_argument("--requests", type=Path, required=True)
            command.add_argument("--budget", type=Path, required=True)
            command.add_argument("--journal", type=Path)
    outcome = commands.add_parser("record-outcome", help="record execution status separately from scientific interpretation")
    outcome.add_argument("bundle", type=Path)
    outcome.add_argument("before", type=Path)
    outcome.add_argument("after", type=Path)
    outcome.add_argument("--request", type=Path, required=True)
    outcome.add_argument("--execution-status", choices=["completed", "failed", "cancelled"], required=True)
    outcome.add_argument("--interpretation", choices=["supportive", "unfavorable", "inconclusive", "not_assessed"], required=True)
    outcome.add_argument("--evidence-ref", action="append", default=[])
    outcome.add_argument("--rationale", required=True)
    outcome.add_argument("--journal", type=Path, required=True)
    outcome.set_defaults(command_handler=_outcome)
