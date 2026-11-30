#!/usr/bin/env python3
"""One bounded tool-free provider call; write sanitized observed metadata only."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trex.identity import atomic_json
from trex.llm.claude_cli_client import ClaudeCLIClient, ClaudeCLIError
from trex.llm.profiles import CAMPAIGN_LLM_PROFILES, get_profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--profile", choices=sorted(CAMPAIGN_LLM_PROFILES - {"qwen_v1"}))
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"))
    args = parser.parse_args()
    profile = get_profile(args.profile) if args.profile else None
    model = args.model or (profile.requested_model.split("/", 1)[1] if profile else "claude-opus-5")
    effort = args.effort or (profile.effort if profile else "medium")
    if profile and (model != profile.requested_model.split("/", 1)[1] or effort != profile.effort):
        parser.error("--model and --effort must match the named frozen profile")
    if args.output.exists():
        raise ValueError("Qualification receipt already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    client = ClaudeCLIClient(model=model, enable_thinking=True, effort=effort,
                             timeout=90, max_retries=0)
    receipt = {"schema": "trex.claude-provider-qualification.v1",
               "created_at": datetime.now(timezone.utc).isoformat(),
               "scope": "transport_only_not_agentic_dispatch",
               "requested_model": model, "requested_effort": effort,
               "llm_profile": profile.name if profile else None,
               "llm_profile_sha256": profile.as_record()["profile_sha256"] if profile else None,
               "client_sha256": hashlib.sha256(Path(sys.modules[ClaudeCLIClient.__module__].__file__).read_bytes()).hexdigest()}
    try:
        result = client.chat([{"role": "user", "content": 'Return exactly {"transport":"ok"}.'}],
                             system="Return the requested JSON only. No tools are available.", max_tokens=256)
        receipt.update(status="complete", response=result.text, resolved_model=result.model, usage=result.usage)
    except ClaudeCLIError as exc:
        receipt.update(status="incomplete", failure=str(exc), usage=exc.usage)
    atomic_json(args.output, receipt)
    print(json.dumps({"status": receipt["status"], "receipt": str(args.output),
                      "resolved_model": receipt.get("resolved_model")}))
    return 0 if receipt["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
