"""Lossless sharing of repeated values in the current decision input only.

No archive, lookup row, execution authority, scientific value or selection changes.
Render from the canonical input again whenever the packer changes that input.
"""
from __future__ import annotations

from copy import deepcopy
import json

SHARED = "decision_shared"
from ..decision_sharing_contract import LEGEND


def _json(value):
    """Type-sensitive JSON identity; do not coerce non-JSON inputs."""
    def valid(item):
        if isinstance(item, dict):
            return all(type(k) is str and valid(v) for k, v in item.items())
        if isinstance(item, list):
            return all(valid(v) for v in item)
        return item is None or type(item) in (str, int, float, bool)
    if not valid(value):
        return None
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError):
        return None


def _size(value):
    encoded = _json(value)
    return None if encoded is None else len(json.dumps(encoded).encode())


def _path(parts):
    path = "input:"
    for i, part in enumerate(parts):
        if type(part) is int:
            path += f"[{part}]"
        elif part and not any(c in part for c in ".[]"):
            path += ("." if i else "") + part
        else:
            path += "[" + json.dumps(part) + "]"
    return path


def _parts(path):
    if not isinstance(path, str) or not path.startswith("input:"):
        raise ValueError("Malformed decision sharing input path")
    text, result, pos = path[6:], [], 0
    decoder = json.JSONDecoder()
    while pos < len(text):
        if text[pos] == "[":
            try:
                part, length = decoder.raw_decode(text[pos + 1:])
            except (ValueError, TypeError) as exc:
                raise ValueError("Malformed decision sharing input path") from exc
            pos += length + 1
            if pos >= len(text) or text[pos] != "]" or type(part) not in (str, int):
                raise ValueError("Malformed decision sharing input path")
            if type(part) is int and part < 0:
                raise ValueError("Malformed decision sharing input path")
            result.append(part)
            pos += 1
        else:
            if result:
                if text[pos] != ".":
                    raise ValueError("Malformed decision sharing input path")
                pos += 1
            start = pos
            while pos < len(text) and text[pos] not in ".[":
                pos += 1
            if start == pos:
                raise ValueError("Malformed decision sharing input path")
            result.append(text[start:pos])
    if not result:
        raise ValueError("Malformed decision sharing input path")
    return result


def _resolve(body, parts):
    value = body
    try:
        for part in parts:
            if isinstance(value, list):
                if type(part) is not int or part < 0:
                    raise ValueError("Invalid decision sharing list index")
            elif not isinstance(value, dict) or type(part) is not str:
                raise ValueError("Invalid decision sharing source")
            value = value[part]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Missing decision sharing source") from exc
    return value


def _families(body):
    evidence = body.get("evidence")
    execution = evidence.get("execution_realization") if isinstance(evidence, dict) else None
    records = execution.get("work_records") if isinstance(execution, dict) else None
    selections = records.get("selection_by_family") if isinstance(records, dict) else None
    if isinstance(selections, dict):
        for family, summary in selections.items():
            if isinstance(summary, dict):
                yield ("evidence", "execution_realization", "work_records", "selection_by_family", family), summary


def _examples(body):
    evidence = body.get("evidence") or {}
    records = (evidence.get("execution_realization") or {}).get("work_records") or {}
    for index, row in enumerate(records.get("entries", [])):
        if isinstance(row, dict):
            yield ("evidence", "execution_realization", "work_records", "entries", index), row


def _summary_owners(body):
    evidence = body.get("evidence")
    if isinstance(evidence, dict):
        yield ("evidence",), evidence
    for index, entry in enumerate(body.get("context_expansions") or []):
        if isinstance(entry, dict) and isinstance(entry.get("row"), dict):
            yield ("context_expansions", index, "row"), entry["row"]


def _independent_failure_examples(body):
    for path, owner in _summary_owners(body):
        block = owner.get("independent_evaluations") or {}
        for i, group in enumerate(block.get("protocols", [])):
            for j, example in enumerate((group.get("failures") or {}).get("examples", [])):
                yield (*path, "independent_evaluations", "protocols", i, "failures", "examples", j), example
    for index, page in enumerate(body.get("context_pages") or []):
        request = page.get("request") or {}
        field = request.get("field")
        field = [field] if isinstance(field, str) else field
        data = page.get("data")
        if field == ["independent_evaluations"] and isinstance(data, dict):
            groups, path = data.get("protocols", []), ("context_pages", index, "data", "protocols")
        elif field == ["independent_evaluations", "protocols"] and isinstance(data, list):
            groups, path = data, ("context_pages", index, "data")
        else:
            continue
        for i, group in enumerate(groups):
            for j, example in enumerate((group.get("failures") or {}).get("examples", [])):
                yield (*path, i, "failures", "examples", j), example


def _work_failure_examples(body):
    for path, owner in _summary_owners(body):
        records = (owner.get("execution_realization") or {}).get("work_records") or {}
        for index, row in enumerate(records.get("entries", [])):
            failure = row.get("failure") if isinstance(row, dict) else None
            if isinstance(failure, dict):
                yield (*path, "execution_realization", "work_records", "entries", index, "failure"), failure


def _shared_failure_facts(body, failure):
    from ..execution.failure_evidence import compact_failure_facts
    source = deepcopy(failure)
    execution = source.get("execution") or {}
    if "configuration_ref" in execution:
        execution["configuration"] = deepcopy(_resolve(body, _parts(execution["configuration_ref"])))
    return compact_failure_facts(source)


PARENT_FACTS = ("family", "metrics")


def _parent_rows(body):
    from ..identity import digest
    context = body.get("task_context") or {}
    records = ((body.get("evidence") or {}).get("execution_realization") or {}).get("work_records") or {}
    parents = records.get("parents") or {}
    for index, row in enumerate(context.get("input_rows") or []):
        if not isinstance(row, dict) or not isinstance(row.get("ref"), dict):
            continue
        key = digest(row["ref"])
        parent = parents.get(key)
        if (isinstance(parent, dict) and parent.get("status") == "recorded"
                and _json(parent.get("ref")) == _json(row["ref"])):
            yield ("task_context", "input_rows", index), row, key, parent


def _histories(body):
    candidates = body.get("candidates")
    if isinstance(candidates, list):
        for index, candidate in enumerate(candidates):
            history = candidate.get("recorded_setup_history") if isinstance(candidate, dict) else None
            if isinstance(history, dict):
                yield ("candidates", index, "recorded_setup_history"), history


def _ledger_row(body, route_id):
    evidence = body.get("evidence")
    ledger = evidence.get("route_ledger") if isinstance(evidence, dict) else None
    if not isinstance(ledger, dict) or not isinstance(ledger.get("routes"), dict):
        return None
    columns, row = ledger.get("columns"), ledger["routes"].get(route_id)
    if (not isinstance(columns, (list, tuple)) or not columns
            or any(type(c) is not str for c in columns) or len(set(columns)) != len(columns)
            or not isinstance(row, list) or len(row) != len(columns)):
        return None
    mapped = dict(zip(columns, row))
    # The existing candidate-history renderer omits only this empty compatibility key.
    if mapped.get("operator_id") is None:
        mapped.pop("operator_id", None)
    return mapped


def _reserved(body):
    if SHARED in body:
        return True
    if any(isinstance(row, dict) and "parent_facts_ref" in row
           for row in (body.get("task_context") or {}).get("input_rows", [])):
        return True
    if any("semantics_ref" in summary for _, summary in _families(body)):
        return True
    for _, example in _examples(body):
        failure = example.get("failure")
        execution = failure.get("execution") if isinstance(failure, dict) else None
        if isinstance(execution, dict) and "configuration_ref" in execution:
            return True
    if any("failure_facts_ref" in example for _, example in _independent_failure_examples(body)):
        return True
    return any("row_ref" in history for _, history in _histories(body))


def present(body, *, share_parents=True):
    """Return a private wire view and metadata, sharing only exact duplicates.

    The caller owns profile gating. Historical similarly named fields stay intact.
    All savings include the shared-value table and its explanatory legend.
    """
    out = deepcopy(body)
    metadata = {"changed": False, "changes": [], "saved_transmitted_bytes": 0}
    if not isinstance(body, dict):
        return out, metadata
    if _reserved(body):
        return out, metadata
    before = _size(body)
    if before is None:
        return out, metadata
    shared, changes = {"meaning": LEGEND}, []

    # Common wording belongs to the displayed collection; each family keeps its facts.
    repeated = {}
    for path, summary in _families(out):
        text = summary.get("semantics")
        if isinstance(text, str) and text:
            repeated.setdefault(text, []).append((path, summary))
    for text, members in repeated.items():
        if len(members) < 2:
            continue
        table = shared.get("execution_semantics", {})
        key = f"s{len(table) + 1}"
        source = _path((SHARED, "execution_semantics", key))
        old_size = sum(_size({"semantics": text}) for _ in members)
        new_size = sum(_size({"semantics_ref": source}) for _ in members) + _size({key: text})
        if new_size >= old_size:
            continue
        shared.setdefault("execution_semantics", {})[key] = text
        for path, summary in members:
            del summary["semantics"]
            summary["semantics_ref"] = source
            changes.append({"path": _path((*path, "semantics")), "source": source})

    # A failure may be from downstream AF2; equal values, never its worker label,
    # decide whether its settings can reuse this example's native configuration.
    for path, example in _examples(out):
        configuration, failure = example.get("configuration"), example.get("failure")
        execution = failure.get("execution") if isinstance(failure, dict) else None
        if (not isinstance(configuration, dict) or configuration.get("status") != "recorded"
                or not isinstance(execution, dict) or execution.get("configuration_status") != "recorded"):
            continue
        value, own = configuration.get("value"), execution.get("configuration")
        signature = _json(value)
        if (not isinstance(value, dict) or not isinstance(own, dict) or signature is None
                or signature != _json(own)):
            continue
        source = _path((*path, "configuration", "value"))
        if _size({"configuration_ref": source}) >= _size({"configuration": own}):
            continue
        del execution["configuration"]
        execution["configuration_ref"] = source
        changes.append({"path": _path((*path, "failure", "execution", "configuration")), "source": source})

    # Reuse only facts from the same complete raw-result reference, not a same-ID retry.
    for path, example in _independent_failure_examples(out):
        reference = example.get("ref")
        if not isinstance(reference, dict):
            continue
        for source_path, failure in _work_failure_examples(out):
            if _json(reference) != _json(failure.get("detail_ref")):
                continue
            facts = _shared_failure_facts(out, failure)
            if any(key not in example or _json(example[key]) != _json(value) for key, value in facts.items()):
                continue
            source = _path(source_path)
            if _size({"failure_facts_ref": source}) >= _size(facts):
                continue
            for key in facts:
                del example[key]
            example["failure_facts_ref"] = source
            changes.append({"path": _path(path), "source": source})
            break

    if share_parents:
        # Exact parent facts have one displayed owner; all distinct input-row fields stay.
        for path, row, key, parent in _parent_rows(out):
            if not all(field in row and field in parent and _json(row[field]) is not None
                       and _json(row[field]) == _json(parent[field]) for field in PARENT_FACTS):
                continue
            if _size({"parent_facts_ref": key}) >= _size({field: row[field] for field in PARENT_FACTS}):
                continue  # A reference must not cost more than the facts it replaces.
            for field in PARENT_FACTS:
                del row[field]
            row["parent_facts_ref"] = key
            changes.append({"path": _path(path), "source": _path(("evidence", "execution_realization", "work_records", "parents", key))})

    # Exact candidate-bound route history can share a shown columnar row, or one
    # mapping when multiple candidates repeat a route missing from the shown ledger.
    repeated_routes = {}
    for path, history in _histories(out):
        rid, row = history.get("route_id"), history.get("row")
        signature = _json(row)
        if isinstance(rid, str) and rid and isinstance(row, dict) and signature is not None:
            repeated_routes.setdefault((rid, signature), []).append((path, history))
    for (rid, signature), members in repeated_routes.items():
        row = members[0][1]["row"]
        shown = _ledger_row(out, rid)
        if shown is not None and _json(shown) == signature:
            source = _path(("evidence", "route_ledger", "routes", rid))
            if _size({"row_ref": source}) >= _size({"row": row}):
                continue
        else:
            if len(members) < 2:
                continue
            table = shared.get("route_rows", {})
            key = f"r{len(table) + 1}"
            entry = {"route_id": rid, "row": deepcopy(row)}
            source = _path((SHARED, "route_rows", key, "row"))
            old_size = sum(_size({"row": row}) for _ in members)
            new_size = sum(_size({"row_ref": source}) for _ in members) + _size({key: entry})
            if new_size >= old_size:
                continue
            shared.setdefault("route_rows", {})[key] = entry
        for path, history in members:
            del history["row"]
            history["row_ref"] = source
            changes.append({"path": _path((*path, "row")), "source": source})
    if not changes:
        return out, metadata
    out[SHARED] = shared
    saved = before - _size(out)
    if saved <= 0:
        return deepcopy(body), metadata
    return out, {"changed": True, "changes": changes, "saved_transmitted_bytes": saved}


def expand(body):
    """Return a private exact reconstruction of our known wire representation.

    Never resolve lookup payloads or historical similarly named fields. Invalid
    generated aliases fail explicitly rather than inventing a value or taking a
    different candidate/route/configuration as the source.
    """
    out = deepcopy(body)
    shared = out.get(SHARED) if isinstance(out, dict) else None
    if not isinstance(shared, dict) or shared.get("meaning") != LEGEND:
        return out
    if set(shared) - {"meaning", "execution_semantics", "route_rows"}:
        raise ValueError("Unknown decision sharing table")
    for _, summary in _families(out):
        if "semantics_ref" not in summary:
            continue
        parts = _parts(summary["semantics_ref"])
        if ("semantics" in summary or len(parts) != 3
                or parts[:2] != [SHARED, "execution_semantics"]):
            raise ValueError("Conflicting execution semantics source")
        text = _resolve(out, parts)
        if not isinstance(text, str):
            raise ValueError("Invalid execution semantics source")
        summary["semantics"] = text
        del summary["semantics_ref"]
    for path, example in _examples(out):
        failure = example.get("failure")
        execution = failure.get("execution") if isinstance(failure, dict) else None
        if not isinstance(execution, dict) or "configuration_ref" not in execution:
            continue
        parts = _parts(execution["configuration_ref"])
        configuration = example.get("configuration")
        if ("configuration" in execution or parts != list((*path, "configuration", "value"))
                or not isinstance(configuration, dict) or configuration.get("status") != "recorded"
                or execution.get("configuration_status") != "recorded"):
            raise ValueError("Conflicting failure configuration source")
        value = _resolve(out, parts)
        if not isinstance(value, dict) or _json(value) is None:
            raise ValueError("Invalid failure configuration source")
        execution["configuration"] = deepcopy(value)
        del execution["configuration_ref"]
    work_sources = {_path(path): failure for path, failure in _work_failure_examples(out)}
    for _, example in _independent_failure_examples(out):
        if "failure_facts_ref" not in example:
            continue
        source = example["failure_facts_ref"]
        failure = work_sources.get(source) if isinstance(source, str) else None
        if (failure is None or _json(example.get("ref")) != _json(failure.get("detail_ref"))
                or any(key in example for key in ("category", "config", "reason"))):
            raise ValueError("Conflicting independent failure facts source")
        example.update(_shared_failure_facts(out, failure))
        del example["failure_facts_ref"]
    # Resolve only our generated parent markers, using the same exact RecordRef.
    context = out.get("task_context") or {}
    records = ((out.get("evidence") or {}).get("execution_realization") or {}).get("work_records") or {}
    parents = records.get("parents") or {}
    from ..identity import digest
    for row in context.get("input_rows") or []:
        if not isinstance(row, dict) or "parent_facts_ref" not in row:
            continue
        key = row["parent_facts_ref"]
        parent = parents.get(key) if isinstance(key, str) else None
        if (not isinstance(row.get("ref"), dict) or digest(row["ref"]) != key
                or not isinstance(parent, dict) or parent.get("status") != "recorded"
                or _json(row["ref"]) != _json(parent.get("ref"))
                or any(field in row or field not in parent for field in PARENT_FACTS)):
            raise ValueError("Conflicting parent facts source")
        for field in PARENT_FACTS:
            row[field] = deepcopy(parent[field])
        del row["parent_facts_ref"]

    for _, history in _histories(out):
        if "row_ref" not in history:
            continue
        parts, rid = _parts(history["row_ref"]), history.get("route_id")
        if "row" in history or not isinstance(rid, str) or not rid:
            raise ValueError("Conflicting candidate route source")
        if len(parts) == 4 and parts[:3] == ["evidence", "route_ledger", "routes"] and parts[3] == rid:
            row = _ledger_row(out, rid)
        elif len(parts) == 4 and parts[:2] == [SHARED, "route_rows"] and parts[3] == "row":
            entry = _resolve(out, parts[:3])
            if not isinstance(entry, dict) or entry.get("route_id") != rid:
                raise ValueError("Candidate route identity mismatch")
            row = entry.get("row")
        else:
            raise ValueError("Invalid candidate route source")
        if not isinstance(row, dict) or _json(row) is None:
            raise ValueError("Missing or malformed candidate route row")
        history["row"] = deepcopy(row)
        del history["row_ref"]
    del out[SHARED]
    return out
