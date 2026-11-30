"""Identity/option boundaries, not native GPU or provider qualification."""
import pytest

from trex.arcrefine_input import build_input
from trex.af2_observation import file_sha256
from trex.identity import RecordRef


from trex.tests.fixtures.arcrefine_input import parent  # noqa: F401


def test_exact_trimer_parent_and_official_defaults(parent):
    value = build_input(**parent)
    config = value["official_config"]
    assert config["parent_sequence"] == "A"
    assert [x["id"] for x in config["targets"]] == ["A", "B", "C"]
    assert all(x["use_msa"] for x in config["targets"])
    assert "phase_steps" not in config  # defaults belong to pinned upstream
    assert "cross_weight" not in config
    assert value["parent_ref"] == parent["parent_ref"].to_dict()
    assert value["experimental_endpoints"] == "unmeasured"


@pytest.mark.parametrize("change", [
    {"parent_sha256": "b" * 64},
    {"target_sequences": {"A": "G", "B": "A", "C": "A"}},
    {"target_sequences": {"A": "A", "B": "A"}},
    {"binder_chain": "A"}, {"seed": True}, {"use_target_msa": 1},
    {"native_parameters": {"cross_weight": .5}},
    {"native_parameters": {"phase_steps": [50, 50, 0]}},
    {"native_parameters": {"num_samples": True}},
])
def test_refuse_identity_drift_or_custom_science(parent, change):
    with pytest.raises(ValueError):
        build_input(**{**parent, **change})


def test_native_choice_is_preserved(parent):
    params = {"phase_steps": [2, 3, 1], "num_samples": 2, "carryover": False}
    result = build_input(**parent, native_parameters=params)
    assert all(result["official_config"][k] == v for k, v in params.items())
