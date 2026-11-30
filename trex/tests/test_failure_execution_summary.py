"""A result owns its diagnostic, recorded execution conditions and content identity."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from trex.execution.failure_evidence import failure_summary, summarize_failures
from trex.identity import digest
from trex.schemas import ResultRecord, to_jsonable


def result(rid="R1", category="oom", **bins):
    failure = ({"failure_category": category, "failure_certainty": "observed_signature",
                "failure_phase": "backend_execution", "failure_excerpt": "CUDA out of memory"}
               if category else {})
    return ResultRecord(rid, ["candidate-" + rid], "target", "complexa_best_of_n", 
                        {},   .1,
                        "nonzero_exit" if category else "ok", {**failure, **bins},
                        {"worker_log": "/recorded/log", "failure_log_tail_sha256": "a" * 64})


def config(batch, *, effective=None):
    return json.dumps({"requested_config": {"batch_size": batch},
                       "effective_config": {"batch_size": batch if effective is None else effective},
                       "effective_config_scope": "recorded overrides",
                       "effective_memory_environment": {"allocator": "recorded"}})


def test_failures_keep_their_own_settings_across_interleaved_success():
    rows = [result("A", effective_launch_config=config(8, effective=4), worker_launch_key="launch-A"),
            result("B", category=None, effective_launch_config=config(2), worker_launch_key="launch-B"),
            result("C", category="parser", effective_launch_config=config(1), worker_launch_key="launch-C",
                   failure_excerpt="ValueError: output incomplete")]
    before = deepcopy(rows)
    counts, examples = summarize_failures(rows)
    assert counts == {"oom": 1, "parser": 1}
    assert [x["result_id"] for x in examples] == ["A", "C"]
    for source, shown in zip((rows[0], rows[2]), examples):
        assert shown["execution"]["launch_key"] == source.bins["worker_launch_key"]
        assert shown["execution"]["configuration"] == json.loads(source.bins["effective_launch_config"])
        assert shown["result_sha256"] == digest(to_jsonable(source))
    assert examples[0]["execution"]["configuration"]["requested_config"]["batch_size"] == 8
    assert examples[0]["execution"]["configuration"]["effective_config"]["batch_size"] == 4
    assert rows == before


@pytest.mark.parametrize("raw,status,expected", [
    (None, "missing", None), ("", "missing", None), ("{broken", "invalid", None),
    ("null", "invalid", None), ("[]", "invalid", None), ("true", "invalid", None),
    ("3", "invalid", None), ('{"effective_config":{"temperature":NaN}}', "invalid", None),
    ('{"effective_config":{"temperature":Infinity}}', "invalid", None),
    ("{}", "recorded", {}),
    ('{"requested_config":{"batch_size":8}}', "recorded", {"requested_config": {"batch_size": 8}}),
])
def test_missing_invalid_and_requested_only_configuration_is_not_inferred(raw, status, expected):
    row = result(**({"effective_launch_config": raw} if raw is not None else {}))
    shown = failure_summary(row)
    assert shown["execution"] == {"launch_key": None, "configuration_status": status,
                                  "configuration": expected}
    assert shown["result_sha256"] == digest(to_jsonable(row))
    if expected is not None:
        assert "effective_config" not in expected


def test_native_no_final_diagnosis_keeps_controller_and_parser_causes_distinct():
    row = result(category="resource_limit", failure_phase="lease_supervision",
                 failure_certainty="controller_resource_authority",
                 failure_excerpt="resource_lease_expired:fixture", secondary_parser_error="ValueError: no final",
                 native_ledger_classification="zero_finals_native_rejection_and_unfinished",
                 native_ledger_reasons="native_rejection,unfinished",
                 native_ledger_finals=json.dumps({"total": 0, "by_eligibility": {"rejected": 2}}),
                 native_ledger_trajectories=json.dumps({"total": 3, "unfinished": 1}))
    shown = failure_summary(row)
    assert shown["category"] == "resource_limit"
    assert shown["certainty"] == "controller_resource_authority"
    assert shown["phase"] == "lease_supervision"
    assert shown["excerpt"] == ("Controller stop reason: resource_lease_expired:fixture\n"
                                "Secondary parser error: ValueError: no final")
    assert shown["native_diagnostics"] == {
        "classification": "zero_finals_native_rejection_and_unfinished", "reasons": "native_rejection,unfinished",
        "finals": {"total": 0, "by_eligibility": {"rejected": 2}}, "trajectories": {"total": 3, "unfinished": 1}}


def test_malformed_native_counts_are_unknown_with_explicit_field_marker():
    row = result(native_ledger_classification="partial", native_ledger_finals="[]", native_ledger_trajectories="{broken")
    shown = failure_summary(row)["native_diagnostics"]
    assert shown == {"classification": "partial", "reasons": None, "finals": None,
                     "trajectories": None, "invalid_fields": ["finals", "trajectories"]}
    missing = failure_summary(result(native_ledger_classification="partial"))["native_diagnostics"]
    assert missing == {"classification": "partial", "reasons": None, "finals": None, "trajectories": None}


def test_old_record_has_explicit_unknown_settings_without_native_diagnosis():
    shown = failure_summary(result())
    assert shown["execution"] == {"launch_key": None, "configuration_status": "missing", "configuration": None}
    assert "native_diagnostics" not in shown
    assert shown["worker_log"] == "/recorded/log"
    assert shown["log_tail_sha256"] == "a" * 64


def test_counts_operator_exclusion_and_latest_four_selection_are_unchanged():
    rows = [result(str(i), effective_launch_config=config(i + 1)) for i in range(6)]
    rows.insert(2, result("operator", category="operator_interrupt"))
    rows.append(result("success", category=None))
    counts, examples = summarize_failures(rows)
    assert counts == {"oom": 6}
    assert [x["result_id"] for x in examples] == ["2", "3", "4", "5"]
    assert summarize_failures([result("operator", category="operator_interrupt")]) == ({}, [])


def test_decoded_settings_and_native_counts_do_not_alias_source_or_other_calls():
    row = result(effective_launch_config=config(8), native_ledger_finals=json.dumps({"by_eligibility": {"rejected": 2}}))
    before = deepcopy(row)
    first = failure_summary(row)
    first["execution"]["configuration"]["effective_config"]["batch_size"] = 1
    first["native_diagnostics"]["finals"]["by_eligibility"]["rejected"] = 99
    second = failure_summary(row)
    assert second["execution"]["configuration"]["effective_config"]["batch_size"] == 8
    assert second["native_diagnostics"]["finals"]["by_eligibility"]["rejected"] == 2
    assert row == before
    assert second["result_sha256"] == digest(to_jsonable(before))


def test_unhashable_record_reports_unknown_identity_without_erasing_diagnostic():
    row = replace(result(), metrics={"invalid": float("nan")})
    shown = failure_summary(row)
    assert shown["result_sha256"] is None
    assert shown["result_identity_error"].startswith("ValueError:")
    assert shown["excerpt"] == "CUDA out of memory"
    assert shown["category"] == "oom"
