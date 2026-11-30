"""Ephemeral rejected output for the existing same-tick schema re-invocation.

Never a fact source, persisted memory, new retry, or schema repair in code.
"""
from ..prompt_resources import text as _prompt_text
import hashlib
import json

from .context_packing import pack_request, request_bytes


def repair_context(output, rows, context):
    """Bind the exact rejected response to its old view; no scientific edits."""
    from ..reference_transport import enabled

    if enabled(context):
        # Free-text aliases cannot safely be rebound in the refreshed view.
        return None
    errors = [{key: row.get(key) for key in
               ("code", "reason", "subject_ref", "source_snapshot_id")}
              for row in rows if row.get("stage") == "schema"]
    raw = getattr(output, "raw_text", "")
    if not errors or not raw:
        return None
    repair = {"source_snapshot_id": context.get("snapshot_id"),
              "source_context_sha256": context.get("context_sha256"),
              "rejected_output": raw, "errors": errors}
    if any(code in str(error.get("reason", "")) for error in errors for code in EMPTY_PLAN_ERRORS):
        repair["gpu_state"] = gpu_state(context)
    return repair


#: Rejections of a reply without cards; the re-ask states what an empty plan leaves idle.
EMPTY_PLAN_ERRORS = ("abstain_not_allowed", "no_cards")


def gpu_state(context):
    """Launch slots this decision may fill and the GPU launches still running, from the same view.

    ``dispatch_slots`` counts launches the decision may approve now: free GPU workers minus
    queued work, or one look-ahead launch when every worker is busy and nothing is queued.
    It is not a count of idle GPUs."""
    active = context.get("active_work") if isinstance(context.get("active_work"), dict) else {}
    items = active.get("items") or {}
    rows = items.values() if isinstance(items, dict) else items
    running = sum(1 for row in rows if isinstance(row, dict) and row.get("state") == "claimed"
                  and row.get("started_at") is not None and row.get("native_resource") != "cpu")
    return {"launch_slots_this_tick": context.get("dispatch_slots"),
            "running_gpu_launches": running,
            "effect_of_no_cards": "these launch slots stay unused until the next planning tick; "
                                  "propose 1-4 cards"}


#: Every citation error code gets the citation guidance (not only empty/unresolved).
CITATION_ERRORS = ("evidence_refs_empty", "unresolved_evidence_refs", "no_resolvable_evidence_refs",
                   "unknown_evidence_refs", "unresolved_typed_evidence_ref", "malformed_typed_evidence_ref",
                   "bad_evidence_ref_type", "unresolved_input_evidence_refs", "evidence_refs_dropped")


def _citation_examples(payload):
    """Transmitted field paths only, never selected evidence or a correction of the model's
    citation. No tick_id: an identifier is not a justification."""
    evidence = payload.get("evidence") if isinstance(payload, dict) else None
    examples = (["evidence." + key for key in ("state_label", "strict_count", "run_su_count") if key in evidence]
                if isinstance(evidence, dict) else [])
    context = payload.get("task_context") if isinstance(payload, dict) else None
    if isinstance(context, dict) and isinstance(context.get("summary_ref"), dict):
        examples.append("task_context.summary_ref")
    return examples


def pack_with_repair(body, system_prompt, repair, *, max_bytes=None, role=None):
    """Include quoted output only when no original input content is displaced."""
    baseline = pack_request(body, system_prompt, max_bytes=max_bytes, role=role)
    if repair is None:
        return baseline
    appendix = (
        _prompt_text('llm.planner_repair.pack_with_repair.39')
        + json.dumps(repair, ensure_ascii=True, sort_keys=True)
    )
    # Final sharing can leave room that the packer's earlier retention pass did
    # not have. Add the quote to the already packed request so no fact is evicted.
    system = baseline["system"] + appendix
    citation_examples_status = None
    if any(isinstance(row, dict) and any(error in str(row.get("reason", "")) + str(row.get("code", ""))
           for error in CITATION_ERRORS)
           for row in repair.get("errors", [])):
        # The same citation block as the Planner prompt, as an instruction after the
        # quoted output (which is explicitly not an instruction). Examples describe current
        # transmitted keys only; hidden fields are never advertised.
        examples = _citation_examples(json.loads(baseline["payload"]))
        guidance = ("\n\nCITATION RULES (instruction for the reported citation errors):\n"
                    + _prompt_text('campaign_contract.PLANNER_CITATION_RULES')
                    + (json.dumps({"copyable_evidence_ref_examples": examples}, ensure_ascii=True)
                       if examples else ""))
        guided = system + guidance
        if request_bytes(guided, baseline["payload"]) <= baseline["receipt"]["max_request_bytes"]:
            system = guided
            appendix += guidance
            citation_examples_status = "included"
        else:
            citation_examples_status = "omitted_to_preserve_quote"
    size = request_bytes(system, baseline["payload"])
    included = size <= baseline["receipt"]["max_request_bytes"]
    request = baseline
    if included:
        layout = {**baseline["receipt"]["layout"], "request_bytes": size,
                  "system_bytes": len(system.encode()),
                  "system_sha256": hashlib.sha256(system.encode()).hexdigest()}
        request = {**baseline, "system": system,
                   "receipt": {**baseline["receipt"], "request_bytes": size, "layout": layout}}
        if "evidence_exposure" in request:
            from ..evidence_exposure import inventory
            request["evidence_exposure"] = inventory(request, source_expansions=body.get("context_expansions") or ())
    request["receipt"] = {**request["receipt"], "planner_schema_repair": {
        "status": "included" if included else "omitted_to_preserve_current_input",
        "source_snapshot_id": repair["source_snapshot_id"],
        "quoted_bytes": len(appendix.encode("utf-8")),
        **({"citation_examples_status": citation_examples_status}
           if citation_examples_status is not None else {}),
    }}
    return request
