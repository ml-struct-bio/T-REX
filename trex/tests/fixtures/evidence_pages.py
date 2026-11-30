"""Fixtures and helpers that ``test_evidence_pages.py`` shares with other test modules."""

import copy


def page_request(evidence):
    return {"snapshot_id": evidence.task_context["snapshot_id"],
            "needs_context_pages": [{"ref": copy.deepcopy(evidence.task_context["input_rows"][0]["ref"]),
                                     "field": "metrics", "offset": 0, "limit": 16}],
            "rationale": "Read exact metrics without the oversized raw log"}
