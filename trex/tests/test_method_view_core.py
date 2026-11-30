"""Method-specific parameter meanings survive both roles' compact views."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from trex.decision_context import _core_method
from trex.identity import digest
from trex.llm.context_packing import pack_request
from trex.method_view import method_entries
from trex.tests.fixtures.context_restructure import role_body, SMALL

ROOT = Path(__file__).resolve().parents[2]
NOISE_MEANINGS = ("Changes backbone noise only.",
                  "Changes local-latent noise independently (native default 0.1).")


def authored_method(context):
    doc = json.loads((ROOT / "trex/data/config/methods/complexa_beam.json").read_text())
    body = deepcopy(doc["variants"]["structural"])
    body["custom_fact"] = {"assumption": "Exact authored sampling setup"}
    context["method_cards"] = [body]
    context["capabilities"] = {"complexa_beam": {
        "executable": True, "requires_parent_pdb": False,
        "native_parameters": {
            "sc_scale_noise": {"minimum": .05, "maximum": .5},
            "latent_noise_scale": {"enum": [.1, .2]},
            "nsteps": {"minimum": 100, "maximum": 500}},
    }}
    context["method_cards_sha256"] = digest(context["method_cards"])
    context["capability_snapshot_sha256"] = digest(context["capabilities"])


@pytest.mark.parametrize("supervisor", [False, True])
def test_core_preserves_parameter_meaning_when_supervisor_omits_domains(monkeypatch, supervisor):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    context = {}
    authored_method(context)
    raw = deepcopy(context)
    entry = _core_method(method_entries(context)["complexa_beam"], supervisor, modern=True)
    assert entry["custom_fact"] == {"assumption": "Exact authored sampling setup"}
    assert "interpretation_limit" not in entry
    params = entry["native_parameters"]
    for name, meaning in zip(("sc_scale_noise", "latent_noise_scale"), NOISE_MEANINGS):
        assert params[name]["description"] == meaning
        assert meaning not in entry["mechanism"]
    if supervisor:
        assert set(params) == {"sc_scale_noise", "latent_noise_scale"}
        assert all(set(rule) == {"description"} for rule in params.values())
    else:
        assert params["sc_scale_noise"]["minimum"] == .05
        assert params["sc_scale_noise"]["maximum"] == .5
        assert params["latent_noise_scale"]["enum"] == [.1, .2]
        assert params["nsteps"] == {"minimum": 100, "maximum": 500}
    assert context == raw


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_parameter_meanings_survive_actual_compact_role_request(monkeypatch, role):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    body, system = role_body(role, SMALL, mutate=authored_method)
    raw = deepcopy(body)
    request = pack_request(body, system)
    context = json.loads(request["validation_payload"])["task_context"]
    entry = context["methods"]["complexa_beam"]
    wire = request["system"] + request["payload"]
    for name, meaning in zip(("sc_scale_noise", "latent_noise_scale"), NOISE_MEANINGS):
        assert wire.count(meaning) == 1
        assert entry["native_parameters"][name]["description"] == meaning
        assert meaning not in entry["mechanism"]
    if role == "supervisor" and "nsteps" not in entry.get("native_parameters", {}):
        # The compact Supervisor keeps explanations, while exact numeric domains
        # remain absent under its existing core policy.
        assert all(set(rule) == {"description"} for rule in entry["native_parameters"].values())
    assert entry["custom_fact"] == {"assumption": "Exact authored sampling setup"}
    assert "interpretation_limit" not in wire
    assert body == raw
