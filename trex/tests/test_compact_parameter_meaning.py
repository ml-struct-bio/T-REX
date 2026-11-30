"""Parameter semantics survive the exact requests sent to both roles."""
import copy
import json

import pytest

from trex.decision_context import _core_capability
from trex.llm.context_packing import pack_request
from trex.llm.planner_repair import pack_with_repair
from trex.methods.official_defaults import view
from trex.tests.fixtures.context_restructure import role_body, SMALL


@pytest.mark.parametrize("supervisor", [False, True])
def test_core_keeps_parameter_meaning_without_changing_defaults(supervisor):
    defaults = view("complexa_beam")
    original = copy.deepcopy(defaults)
    cap = _core_capability({"executable": True, "omitted_parameter_defaults": defaults},
                           supervisor, modern=True)
    shown = cap["omitted_parameter_defaults"]["reward_i_con_weight"]
    assert shown == {k: defaults["reward_i_con_weight"][k] for k in ("initial", "meaning")}
    if not supervisor:
        assert cap["omitted_parameter_defaults"]["beam_width"] == 4
    assert defaults == original


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_meaning_reaches_compact_wire_and_planner_repair(monkeypatch, role):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    body, system = role_body(role, SMALL)
    requests = [pack_request(body, system)]
    if role == "planner":
        requests.append(pack_with_repair(body, system, {
            "source_snapshot_id": body["task_context"]["snapshot_id"],
            "rejected_output": '{"cards":[]}', "errors": [{"code": "unresolved_evidence_refs"}],
        }, role=role))
    for request in requests:
        assert request["receipt"]["layout"]["static"]["form"] == "compact"
        effective = json.loads(request["validation_payload"])["task_context"]
        for family in ("complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts"):
            meaning = view(family)["reward_i_con_weight"]["meaning"]
            assert meaning in request["system"] + request["payload"]
            assert effective["methods"][family]["omitted_parameter_defaults"]["reward_i_con_weight"]["meaning"] == meaning
