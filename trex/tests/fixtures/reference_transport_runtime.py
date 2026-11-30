"""Fixtures and helpers that ``test_reference_transport_runtime.py`` shares with other test modules."""

import copy
import json
from dataclasses import replace
from trex.identity import digest
from trex.reference_transport import AliasDialogue, PROFILE
from trex.tests.test_dependency_redecision import gated
from trex.tests.fixtures.output_contract_v2 import response


def aliased(evidence):
    evidence = gated(evidence)
    ctx = copy.deepcopy(evidence.task_context)
    ctx["reference_profile"] = PROFILE
    ctx["context_sha256"] = digest({k: v for k, v in ctx.items() if k != "context_sha256"})
    return replace(evidence, task_context=ctx)


def wire_reply(obj, messages, context, role):
    body = json.loads(messages[0]["content"])
    mapping = AliasDialogue(context, role).by_ref
    def refs(v):
        if isinstance(v, dict):
            if set(v) == {"archive_id", "kind", "local_id", "row_sha256"}:
                return mapping[digest(v)]
            return {k: refs(x) for k, x in v.items()}
        if isinstance(v, list):
            return [refs(x) for x in v]
        return v
    return response({**refs(obj), "reference_view_id": body["reference_transport"]["reference_view_id"]})
