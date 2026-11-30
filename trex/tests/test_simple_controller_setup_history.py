"""Parent/config scope must survive aggregation and the smallest candidate view."""
from copy import deepcopy
from dataclasses import replace
import json

from trex.evidence import route_ledger as rl
from trex.tests.fixtures.decision_context_self_describing_view import _cand, _rec, STRICT


def candidate(name, parent, revision="a", config=None, input_hash="b"):
    c = _cand(name, "proteinmpnn_redesign", config or {"num_seqs": 8}, parent)
    return replace(c, intent_contract={
        "execution_parent_ref": {"archive_id": "origin", "kind": "result", "local_id": parent,
                                 "row_sha256": revision * 64},
        "frozen_parent": {"path": "/private/input.pdb", "sha256": input_hash * 64}})


def test_parent_revision_input_and_requested_config_do_not_pool():
    items = [candidate("A", "parent-A"), candidate("B", "parent-B"),
             candidate("revised", "parent-A", revision="c"),
             candidate("config", "parent-A", config={"num_seqs": 16}),
             candidate("input", "parent-A", input_hash="d")]
    batches = {c.candidate_id: {"dispatch_state": "closed", "final_rows": 0, "charged_gpu_h": 0.1}
               for c in items}
    ledger = rl.build([], {}, {c.candidate_id: c for c in items}, batches)["route_ledger"]
    assert len(ledger["routes"]) == len(items)
    for c in items:
        row = rl.ledger_row(ledger, rl.candidate_route_id(c))
        assert row["launches"] == {"closed": 1, "closed_without_finals": 1}
        assert row["closed_without_finals_gpu_h"] == 0.1
        assert row["execution_scope"]["parent_ref"] == c.intent_contract["execution_parent_ref"]
    assert "/private/input.pdb" not in json.dumps(ledger)
    # A de novo action can compare with A without consuming A.
    root = replace(_cand("root", "pxdesign"), intent_contract={
        "primary_comparison_ref": items[0].intent_contract["execution_parent_ref"]})
    assert rl.execution_scope(root) is None
    assert rl.candidate_route_id(root) == rl.candidate_route_id(replace(root, intent_contract={
        "primary_comparison_ref": items[1].intent_contract["execution_parent_ref"]}))


def test_observed_variants_stay_explicit_and_total_cost_is_unchanged():
    c = candidate("a", "parent")
    native = [_rec("n1", c.method_family, 0.2, bins={"effective_launch_config": json.dumps({"temperature": 0.1})}),
              _rec("n2", c.method_family, 0.3)]
    observations = [_rec("L1", "structure_refilter", 0.4, STRICT,
                         {"refilter_source": "n1", "refilter_role": "canonical_score_conversion",
                          "scoring_protocol_sha256": "x", "scoring_protocol_status": "verified"}),
                    _rec("L2", "structure_refilter", 0.5, STRICT,
                         {"refilter_source": "n2", "refilter_role": "canonical_score_conversion",
                          "scoring_protocol_sha256": "y", "scoring_protocol_status": "verified"})]
    built = rl.build(native + observations, {"n1": c, "n2": c}, {"a": c}, {})
    row = rl.ledger_row(built["route_ledger"], rl.candidate_route_id(c))
    assert row["native_gpu_h"] == 0.5 and row["canonical_evaluation_gpu_h"] == 0.9
    assert {e["value"]["scoring_protocol_sha256"] for e in row["evaluation_conditions"]} == {"x", "y"}
    assert row["effective_configurations"] == [{"value": {"temperature": 0.1}, "records": 1},
                                               {"value": None, "records": 1}]


def test_relevant_history_survives_candidate_packing_beyond_global_cap(monkeypatch):
    from trex.supervisor import _candidate_for_prompt
    from trex.llm.context_packing import _candidates, _core_candidates
    from trex.tests.fixtures.selector import _evidence
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    c = candidate("c", "A")
    ledger = rl.build([], {}, {"c": c}, {"c": {"dispatch_state": "closed", "final_rows": 0}})["route_ledger"]
    ev = replace(_evidence("productive"), route_ledger=ledger, task_context={"archive_id": "origin"})
    original = deepcopy(ledger)
    row = _candidate_for_prompt(c, evidence=ev)
    assert rl.view(ledger, 0)["shown"] == 0
    expected = deepcopy(row["recorded_setup_history"])
    out = {"candidates": [row]}
    _candidates(out)
    _core_candidates(out)
    assert out["candidates"][0]["recorded_setup_history"] == expected
    assert out["candidates"][0]["intent_contract"]["execution_parent_ref"] == c.intent_contract["execution_parent_ref"]
    assert ledger == original
    other = _candidate_for_prompt(candidate("d", "B"), evidence=ev)
    assert other["recorded_setup_history"]["status"] == "no_matching_setup_in_ledger"
