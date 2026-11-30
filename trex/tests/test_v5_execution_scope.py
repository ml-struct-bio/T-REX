"""v5 scope is prepared configuration; observation descriptions match execution."""
import json
import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex import campaign_entry as ce
pass

from trex.campaign_objective import PROFILE, execution_scope
from trex.decision_context import core_view, prompt_view
from trex.execution.observation_descriptions import describe
from trex.observations import protocols
from trex.observations.requests import ObservationRejected
from trex.tests.fixtures.campaign_entry_prepare_and_approve import definition, ROOT, EVALUATOR  # noqa: F401
from trex.tests.fixtures.su_primary_goal import goal  # noqa: F401
from trex.tests.fixtures.observations_request_lifecycle import (  # noqa: F401
    obs, campaign, bridge, reproject, admit, item, ref_of, R_ID, MOUSE_ID,
)


SCOPE = {"post_only_methods": ["proton_pottsmpnn_redesign"],
         "post_only_observations": [MOUSE_ID, "proton_energy_decomposition"]}


def scoped(definition, tmp_path, scope=SCOPE):
    data = json.loads(definition.context_path.read_text())
    data["objectives"].update(allocation={"profile": PROFILE}, execution_scope=scope)
    path = tmp_path / "scope.json"
    path.write_text(json.dumps(data))
    return replace(definition, context_path=path)


def test_legacy_and_explicit_empty_scope(definition, tmp_path):
    assert ce.main_scope(definition) == {"post_only_methods": [], "post_only_observations": []}
    override = scoped(definition, tmp_path, {"post_only_methods": [], "post_only_observations": []})
    assert ce.main_scope(override) == ce.main_scope(definition)


@pytest.mark.parametrize("key, ids", [("post_only_methods", ["unknown"]),
    ("post_only_observations", ["unknown"]), ("post_only_observations", ["canonical_af2_binder_aligned"])])
def test_invalid_scope_rejected_before_execution(definition, tmp_path, key, ids):
    with pytest.raises(ce.PrepareError):
        ce.main_scope(scoped(definition, tmp_path, {**SCOPE, key: ids}))


@pytest.mark.parametrize("value", [{}, {**SCOPE, "post_only_methods": 3},
    {**SCOPE, "post_only_methods": [3]}, {**SCOPE, "post_only_methods": ["x", "x"]}])
def test_no_silent_scope_repair(value):
    with pytest.raises(ValueError):
        execution_scope({"objectives": {"allocation": {"profile": PROFILE}, "execution_scope": value}})


@pytest.mark.parametrize("override, expected", [({}, 5),
    ({"sample_seeds": [0, 1, 2], "sample_models": ["esmfold2_full", "esmfold2_fast"]}, 6)])
def test_observation_card_matches_real_admission_and_both_role_core(obs, override, expected):
    adapter, evidence = obs
    adapter.config["campaign"]["observation_protocols"][R_ID].update(override)
    evidence = reproject(adapter, evidence)
    card = evidence.task_context["observation_protocols"][R_ID]["observation_card"]
    assert card["sample_plan"]["predictions_per_attempt"] == expected
    result = admit(adapter, evidence, [item(ref_of(evidence))], "scope-request", "scope-decision")
    admitted = result["observation_requests"][0]
    assert card["cost"]["request_reserved_gpu_h"] == pytest.approx(admitted["reserved_gpu_h"])
    from trex.observations.ledger import records
    record = records(adapter.ledger.read())[admitted["observation_id"]]
    assert record["request_identity"]["seeds"] == card["sample_plan"]["seeds"]
    assert record["frozen_input"]["sample_models"] == card["sample_plan"]["models"]
    view = prompt_view(evidence.task_context)
    for supervisor in (False, True):
        assert core_view(view, supervisor=supervisor)["observation_protocols"][(R_ID)]["observation_card"] == card


def test_missing_cost_is_not_zero_and_no_fake_sample_plan():
    adapter = SimpleNamespace(config={})
    assert describe(adapter, R_ID, {})["cost"]["request_reserved_gpu_h"] is None
    with pytest.raises(ObservationRejected):
        describe(adapter, R_ID, {"sample_seeds": [0, 2]})
    assert describe(adapter, "proton_energy_decomposition", {})["cost"]["request_reserved_gpu_h"] == 0


def test_omitted_post_protocol_cannot_dispatch(obs):
    from trex.execution.control_actions import ActionRejected
    adapter, evidence = obs
    adapter.config["campaign"]["observation_protocols"].pop(MOUSE_ID, None)
    evidence = reproject(adapter, evidence)
    revision = adapter.ledger.read()["revision"]
    with pytest.raises(ActionRejected):
        admit(adapter, evidence, [item(ref_of(evidence), pid=MOUSE_ID, kind='mouse_refold')], "post", "post-d")
    assert adapter.ledger.read()["revision"] == revision
