"""Fixtures and helpers that ``test_excluded_evaluation_lookup.py`` shares with other test modules."""

import json
from trex.identity import digest
from trex.schemas import ResultRecord


def record(name, **changes):
    values = dict(result_id=name, parent_ids=["launch", "parent"], target_id="toy",
                  method_family="esmfold2_fast", metrics={"esmfold2_fast_iptm": .8},
                  gpu_h=.1, exit_status="ok",
                  bins={"output_chain_identity": "verified", "scoring_protocol_status": "verified",
                        "scoring_protocol_sha256": digest("protocol"),
                        "target_sequence_sha256": digest("target"), "critic_usage": "evaluation_only"},
                  artifacts={"output_chain_map": json.dumps({"binder_chain": "B",
                            "sequence_sha256": {"B": digest(name)}})})
    values.update(changes)
    return ResultRecord(**values)
