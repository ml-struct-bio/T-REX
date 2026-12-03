"""Optional snapshot/dialogue-scoped aliases. Canonical records remain authoritative.

The codec operates after canonical packing and before existing validation. Prose
is never rewritten. Persistent prose carries its original alias bindings, outside
the new view's namespace. Mapping receipts are controller-side audit data only.
"""
from copy import deepcopy
import json
import re
from uuid import uuid4

from .identity import RecordRef, digest

from .context_profiles import REFERENCE_ALIASES, reference_profile_name

PROFILE = REFERENCE_ALIASES
FIELDS = {"ref", "input_ref", "execution_parent_ref"}
LISTS = {"comparison_refs", "reason_refs"}
RESULTS = {"input_ref", "execution_parent_ref", "comparison_refs"}
_ALIAS = re.compile(r"\bR[1-9][0-9]*\b")
INSTRUCTION = ("REFERENCE TRANSPORT: repeat reference_view_id from the dynamic header once in your JSON. "
    "Use shown R aliases in typed record-reference fields; "
    "keep input-path evidence_refs and hashless action subject_ref unchanged. "
    "Aliases are local to this view. Text under reference_origin is quoted historical prose: "
    "its aliases retain those original bindings, never the current view's bindings. "
    "Historical prose without a recorded origin has no current alias binding.")


def enabled(context):
    return reference_profile_name(context.get("reference_profile")) == PROFILE


class AliasDialogue:
    def __init__(self, context, role, *, call_id=None):
        self.snapshot_id, self.role = context["snapshot_id"], role
        self.call_id = call_id or uuid4().hex
        refs = {digest(r): RecordRef(**r).to_dict() for r in context.get("detail_refs") or []}
        ordered = sorted(refs.values(), key=lambda r: (r["archive_id"], r["kind"], r["local_id"], r["row_sha256"]))
        self.aliases = {f"R{i+1}": r for i, r in enumerate(ordered)}
        self.by_ref = {digest(r): a for a, r in self.aliases.items()}

    def encode(self, request):
        exposed = set()
        paths = {}
        serialized_refs = {}

        def wire(value, key=None, path=()):
            if key == "reference_origin":
                return deepcopy(value)  # historical namespace, not this view
            reference = value
            if (key == "proton_native_diagnostics_ref" and len(path) >= 2
                    and path[-2] == "bins" and isinstance(value, str)):
                try:
                    reference = RecordRef.from_json(json.loads(value)).to_dict()
                except (TypeError, ValueError):
                    return value
                if reference["kind"] != "result":
                    return value
            if isinstance(reference, dict) and set(reference) == {"archive_id", "kind", "local_id", "row_sha256"}:
                alias = self.by_ref.get(digest(reference))
                if alias:
                    exposed.add(alias)
                    paths[json.dumps(path)] = alias
                    if isinstance(value, str):
                        # Preserve the exact literal so expanded row hashes still round-trip.
                        serialized_refs[json.dumps(path)] = value
                    return alias
            if isinstance(value, dict):
                return {k: wire(v, k, (*path, k)) for k, v in value.items()}
            if isinstance(value, list):
                return [wire(v, path=(*path, i)) for i, v in enumerate(value)]
            return value

        body = json.loads(request["payload"])
        canonical = json.loads(request["validation_payload"])
        _mark_unbound_memory(body)
        _mark_unbound_memory(canonical)
        encoded = wire(body)
        sent_system = request["system"]
        static_components = request.get("static_components")
        # Fixed-column indexes carry ref parts instead of a typed ref object.
        original = (body.get("task_context") or {}).get("input_row_index") or {}
        index = (encoded.get("task_context") or {}).get("input_row_index")
        legend = original.get("legend") or {}
        # Structural packing moves the legend to STATIC CONTEXT; use the effective view for decoding.
        if not legend:
            legend = ((canonical.get("task_context") or {}).get("input_row_index") or {}).get("legend") or {}
        columns = legend.get("columns") or []
        if isinstance(index, dict) and "local_id" in columns and "row_sha256" in columns:
            refs = []
            for i, values in enumerate(original.get("rows") or []):
                entry = dict(zip(columns, values))
                ref = {k: entry.get(k, legend.get(k)) for k in ("archive_id", "kind", "local_id", "row_sha256")}
                alias = self.by_ref.get(digest(ref))
                if alias:
                    exposed.add(alias)
                    paths[json.dumps(("task_context", "input_row_index", "rows", i, "ref"))] = alias
                refs.append({"ref": alias or ref, **{k: v for k, v in entry.items() if k not in {"local_id", "row_sha256"}}})
            index["rows"] = refs
            index["legend"] = {"row_form": "objects; ref is the alias for the exact result revision",
                               "metrics": legend.get("metrics")}
            canonical_index = canonical["task_context"]["input_row_index"]
            canonical_index["rows"] = [{**r, "ref": deepcopy(self.aliases[r["ref"]])
                                        if isinstance(r["ref"], str) else r["ref"]} for r in refs]
            canonical_index["legend"] = deepcopy(index["legend"])
            if static_components is not None:
                from .llm.context_packing import _static_header, encode
                static = deepcopy(static_components["static"])
                static.setdefault("task_context", {}).setdefault("input_row_index", {})["legend"] = index.pop("legend")
                static_payload = encode(static)
                static_sha256 = digest(json.loads(static_payload))
                sent_system = static_components["base_system"] + _static_header(static_components["form"], static_sha256) + static_payload
                encoded["task_context"]["static_context"]["sha256"] = static_sha256
                canonical["task_context"]["static_context"] = deepcopy(encoded["task_context"]["static_context"])
        # Selected-design lines carry the same ref parts: name each by its alias (or whole ref).
        design_index = (body.get("evidence") or {}).get("design_example_index")
        split_designs = (isinstance(design_index, dict) and isinstance(canonical.get("evidence"), dict)
                         and isinstance(encoded.get("evidence"), dict)) and "local_id" in ((design_index.get("legend") or {}).get("columns") or [])
        if split_designs:
            from .design_examples import index_lines
            legend = design_index["legend"]
            sent_lines, canonical_lines = {}, {}
            for group, i, ref, values in index_lines(design_index):
                alias = self.by_ref.get(digest(ref)) if ref is not None else None
                if alias:
                    exposed.add(alias)
                    paths[json.dumps(("evidence", "design_example_index", "groups", group, i, 0))] = alias
                head = values[0] if ref is None else ref
                sent_lines.setdefault(group, []).append([alias or head, *values[2:]])
                canonical_lines.setdefault(group, []).append([head, *values[2:]])
            row_legend = {**{k: v for k, v in legend.items() if k not in {"archive_id", "kind"}},
                          "columns": ["ref", *legend["columns"][2:]]}
            encoded["evidence"]["design_example_index"] = {**design_index, "legend": row_legend, "groups": sent_lines}
            canonical["evidence"]["design_example_index"] = {**design_index, "legend": deepcopy(row_legend),
                                                             "groups": canonical_lines}
        from .evidence_exposure import inventory as exposure_inventory
        validation_payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        inventory = exposure_inventory({**request, "validation_payload": validation_payload})
        records = {digest(r["ref"]): r for r in inventory.get("records") or []}
        manifest = {"profile": PROFILE, "snapshot_id": self.snapshot_id, "call_id": self.call_id,
                    "role": self.role, "aliases": self.aliases,
                    "encoded_paths": paths,
                    "exposed": {a: records.get(digest(self.aliases[a]), {"identity_only": True}) for a in sorted(exposed)},
                    "canonical_effective_view_sha256": digest(canonical)}
        if serialized_refs:
            manifest["serialized_refs"] = serialized_refs
        view_id = digest(manifest)
        encoded["reference_transport"] = {"profile": PROFILE, "reference_view_id": view_id,
                                          "scope": "this snapshot, role and dialogue view only"}
        # Citation-path validation sees the actual wire layout, not hidden hash
        # fields restored for the controller. Only declared transport positions
        # differ between these views; arbitrary prose is never decoded.
        # Decision sharing uses explicit wire-only sources. Preserve those paths for
        # citation checks while canonical validation retains reconstructed values.
        actual = (json.loads(request["wire_validation_payload"])
                  if "decision_shared" in body and request.get("wire_validation_payload")
                  else deepcopy(canonical))
        if "decision_shared" in body and request.get("wire_validation_payload"):
            _mark_unbound_memory(actual)
            if isinstance(index, dict) and "local_id" in columns and "row_sha256" in columns:
                actual.setdefault("task_context", {})["input_row_index"] = deepcopy(canonical["task_context"]["input_row_index"])
            if split_designs and isinstance(actual.get("evidence"), dict):
                actual["evidence"]["design_example_index"] = deepcopy(canonical["evidence"]["design_example_index"])
            if static_components is not None:
                sent_context = encoded.get("task_context") or {}
                if "static_context" in sent_context:
                    actual.setdefault("task_context", {})["static_context"] = deepcopy(sent_context["static_context"])
        for path, alias in paths.items():
            _set(actual, json.loads(path), alias)
        actual["reference_transport"] = deepcopy(encoded["reference_transport"])
        result = {**request, "payload": json.dumps(encoded, sort_keys=True, separators=(",", ":")),
                  "system": sent_system + "\n\n" + INSTRUCTION,
                  "validation_payload": validation_payload,
                  "wire_validation_payload": json.dumps(actual, sort_keys=True, separators=(",", ":")),
                  "reference_transport": {"manifest": manifest, "reference_view_id": view_id}}
        return result


def _set(body, path, value):
    parent = body
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value


def restore_input(payload, receipt):
    """Reconstruct controller refs only at the original encoded field positions."""
    body = json.loads(payload)
    manifest = receipt["manifest"]
    if digest(manifest) != receipt["reference_view_id"]:
        raise ValueError("reference_manifest_mismatch")
    if (body.pop("reference_transport", {}).get("reference_view_id") != receipt["reference_view_id"]):
        raise ValueError("reference_input_view_mismatch")
    for raw_path, alias in manifest["encoded_paths"].items():
        path = json.loads(raw_path)
        item = body
        for key in path:
            item = item[key]
        if item != alias:
            raise ValueError("reference_input_field_mismatch")
        _set(body, path, deepcopy(manifest.get("serialized_refs", {}).get(raw_path, manifest["aliases"][alias])))
    if "decision_shared" in body:
        from .llm.decision_sharing import expand
        body = expand(body)
        from .goal_presentation import expand as expand_goals
        expand_goals(body)
    if digest(body) != manifest["canonical_effective_view_sha256"]:
        raise ValueError("reference_input_content_mismatch")
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def restore(obj, receipt, *, role):
    manifest, view_id = receipt["manifest"], receipt["reference_view_id"]
    if digest(manifest) != view_id or manifest["role"] != role or reference_profile_name(manifest["profile"]) != PROFILE:
        raise ValueError("reference_manifest_mismatch")
    if not isinstance(obj, dict) or obj.get("reference_view_id") != view_id:
        raise ValueError("reference_view_mismatch")
    aliases, exposed = manifest["aliases"], manifest["exposed"]

    def one(value, field):
        if value is None and field == "execution_parent_ref":
            return None
        if not isinstance(value, str) or value not in aliases or value not in exposed:
            raise ValueError("unknown_unshown_or_nonalias_reference")
        ref = aliases[value]
        if field in RESULTS and ref["kind"] != "result":
            raise ValueError("reference_kind_mismatch")
        return deepcopy(ref)

    def walk(value):
        if not isinstance(value, dict):
            return deepcopy(value)
        if "reference_origin" in value:
            raise ValueError("reference_origin_is_controller_derived")
        if "primary_comparison_ref" in value:
            raise ValueError("independent_comparison_reference_is_not_a_response_field")
        out = deepcopy(value)
        for key, child in value.items():
            if key in FIELDS - {"ref"}:
                out[key] = one(child, key)
            elif key in LISTS:
                if not isinstance(child, list):
                    raise ValueError("reference_list_required")
                if key == "comparison_refs":
                    out[key] = []
                    for entry in child:
                        if isinstance(entry, dict) and "ref" in entry:
                            if set(entry) - {"ref", "primary"}:
                                raise ValueError("unknown_comparison_entry_field")
                            out[key].append({**deepcopy(entry), "ref": one(entry["ref"], key)})
                        else:
                            raise ValueError("comparison_entries_require_ref_objects")
                else:
                    out[key] = [one(v, key) for v in child]
            elif key in {"proposals", "requested_observations", "observation_requests"} and isinstance(child, list):
                out[key] = [walk(v) for v in child]
        return out

    raw = {k: v for k, v in obj.items() if k != "reference_view_id"}
    restored, rejected = {}, []
    for field, value in raw.items():
        if field == "assessment_updates" and not isinstance(value, list):
            # Its local schema validator owns malformed optional advisory data.
            restored[field] = deepcopy(value)
            continue
        if field not in {"cards", "candidate_decisions", "actions", "assessment_updates"} or not isinstance(value, list):
            restored[field] = walk(value)
            continue
        kept = []
        for i, item in enumerate(value):
            try:
                restored_item = walk(item)
                if field == "assessment_updates" and isinstance(restored_item, dict):
                    refs = item.get("evidence_refs")
                    if not isinstance(refs, list):
                        raise ValueError("assessment_evidence_refs_must_be_list")
                    restored_item["evidence_refs"] = [one(ref, "assessment_evidence_ref") for ref in refs]
                    if "contrary_evidence_refs" in item:
                        contrary = item["contrary_evidence_refs"]
                        if not isinstance(contrary, list):
                            raise ValueError("contrary_evidence_refs_must_be_list")
                        restored_item["contrary_evidence_refs"] = [one(ref, "assessment_evidence_ref") for ref in contrary]
                if field in {"cards", "assessment_updates"} and isinstance(restored_item, dict):
                    restored_item["reference_origin"] = origin(item, receipt)
                kept.append(restored_item)
            except ValueError as exc:
                row = {"proposal": f"{field}:{i}", "reason": str(exc)}
                if field == "actions" and isinstance(item, dict) and item.get("action") == "continue":
                    subject = item.get("subject_ref")
                    if isinstance(subject, dict) and isinstance(subject.get("local_id"), str):
                        row["continue_candidate_id"] = subject["local_id"]
                rejected.append(row)
        restored[field] = kept
    # Preserve rank order if a rejected action/card also invalidates its ranking.
    return restored, {"reference_view_id": view_id, "rejections": rejected,
                      "reference_origin": origin(raw, receipt)}


def origin(value, receipt):
    manifest = receipt["manifest"]
    mentions = sorted(set(_ALIAS.findall(json.dumps(value, ensure_ascii=False))))
    chosen = set()
    def declared(item):
        if not isinstance(item, dict):
            return
        for key, child in item.items():
            if key in FIELDS and isinstance(child, str):
                chosen.add(child)
            elif (key in LISTS or (key in {"evidence_refs", "contrary_evidence_refs"} and "assessment" in item)) and isinstance(child, list):
                chosen.update(v for v in child if isinstance(v, str))
                if key == "comparison_refs":
                    for member in child:
                        if isinstance(member, dict):
                            declared(member)
            elif key in {"cards", "proposals", "actions", "candidate_decisions", "requested_observations", "observation_requests", "assessment_updates"}:
                for member in child if isinstance(child, list) else []:
                    declared(member)
    declared(value)
    return {"profile": PROFILE, "snapshot_id": manifest["snapshot_id"], "role": manifest["role"],
            "call_id": manifest["call_id"], "reference_view_id": receipt["reference_view_id"],
            "bindings": {a: manifest["aliases"][a] for a in mentions if a in chosen and a in manifest["exposed"]},
            "unresolved_mentions": [a for a in mentions if a not in chosen or a not in manifest["exposed"]],
            "meaning": "Original view; bindings from typed reference fields. Other short labels may be ordinary prose, not references. Never reinterpret them using a new view."}


def _mark_unbound_memory(body):
    """Annotate ambiguous historical labels, without rewriting or resolving prose."""
    def members(value):
        if isinstance(value, dict):
            return value.get("items") or []
        return value if isinstance(value, list) else []

    def mark(item):
        if not isinstance(item, dict) or item.get("reference_origin"):
            return
        prose = {k: item[k] for k in ("description", "reasoning_trace") if k in item}
        mentions = sorted(set(_ALIAS.findall(json.dumps(prose))))
        if mentions:
            item["reference_origin"] = {"status": "unrecorded", "unresolved_mentions": mentions,
                "meaning": "Possible short labels in historical prose; not bound to current aliases or assumed to be references."}

    context = body.get("task_context") or {}
    for group in (body.get("active_hypotheses"), body.get("hypotheses"), context.get("active_question_memory")):
        for item in members(group):
            mark(item)
    for episode in members(context.get("decision_episode_memory")):
        for question in episode.get("questions") or []:
            mark(question)
