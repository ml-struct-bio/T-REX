#!/usr/bin/env python
"""Report actual LLM calls separately from skipped/reused decisions.

Exits nonzero for missing roles, malformed records or low parse success. Valid
abstentions are reported separately; they are not malformed model responses.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROLES = ("planner", "supervisor")
RECORDS = "llm_call_records.jsonl"


def load(archive: Path) -> list[dict]:
    path = archive / RECORDS
    if not path.is_file():
        raise ValueError(f"no {RECORDS} under {archive}")
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("record is not an object")
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        rows.append(row)
    return rows


def invoked(row: dict) -> bool:
    marker = (row.get("provider_usage") or {}).get("invoked")
    if marker is not None:
        return bool(marker)
    if row.get("parse_status") == "no_hypotheses_or_candidates":
        return False
    # Records without a reuse mark: zero-latency, zero-token records are
    # advisory/reuse records. Call errors can have no reported token usage.
    return bool(
        row.get("latency_s")
        or row.get("tokens_in")
        or row.get("tokens_out")
        or row.get("parse_status") in {"call_error", "timeout"}
    )


def summarize(rows: list[dict], min_ok: float = 0.8, min_calls: int = 1) -> dict:
    roles = {}
    for role in ROLES:
        all_rows = [r for r in rows if r.get("role") == role]
        calls = [r for r in all_rows if invoked(r)]
        status = Counter(c.get("parse_status", "unknown") for c in calls)
        n = len(calls)
        ok = status.get("ok", 0)
        roles[role] = {
            "calls": n,
            "skipped_or_reused": len(all_rows) - n,
            "parse_ok": ok,
            "parse_ok_rate": ok / n if n else None,
            "abstentions": sum(bool(c.get("abstain")) for c in calls),
            "fallback_records": sum(bool(c.get("fallback_triggered")) for c in calls),
            "usable_responses": sum(
                c.get("parse_status") == "ok" and not c.get("abstain") for c in calls
            ),
            "status": dict(status),
            "models": sorted({c.get("model", "unknown") for c in calls}),
            "tokens_in": sum(c.get("tokens_in", 0) or 0 for c in calls),
            "tokens_out": sum(c.get("tokens_out", 0) or 0 for c in calls),
            "cost_usd_estimate": sum(
                (c.get("provider_usage") or {}).get("cost_usd", 0) for c in calls
            ),
            "healthy": n >= min_calls and bool(n) and ok / n >= min_ok,
        }
    return {"healthy": all(r["healthy"] for r in roles.values()), "roles": roles}


def report(archive: Path, rows: list[dict], min_ok: float, min_calls: int = 1) -> bool:
    result = summarize(rows, min_ok, min_calls)
    print(f"\n{archive}")
    for role, data in result["roles"].items():
        print(
            f"  {role}: {data['parse_ok']}/{data['calls']} valid; "
            f"{data['skipped_or_reused']} skipped/reused; {data['abstentions']} abstentions; "
            f"{data['fallback_records']} fallback records; "
            f"{'PASS' if data['healthy'] else 'FAIL'}"
        )
        print(
            f"    tokens: {data['tokens_in']:,} in / {data['tokens_out']:,} out; "
            f"API-equivalent cost estimate: ${data['cost_usd_estimate']:.4f}"
        )
    return result["healthy"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", nargs="+", type=Path)
    p.add_argument("--min-ok", type=float, default=0.8)
    p.add_argument("--min-calls", type=int, default=1)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if not 0 <= args.min_ok <= 1 or args.min_calls < 1:
        p.error("--min-ok must be in [0,1]; --min-calls must be positive")
    reports = []
    for archive in args.archives:
        try:
            rows = load(archive)
            result = summarize(rows, args.min_ok, args.min_calls)
            if not args.json:
                report(archive, rows, args.min_ok, args.min_calls)
        except (ValueError, OSError) as exc:
            result = {"healthy": False, "error": str(exc)}
            if not args.json:
                print(str(exc))
        reports.append({"archive": str(archive), **result})
    if args.json:
        print(json.dumps(reports, indent=2))
    return 0 if all(r["healthy"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
