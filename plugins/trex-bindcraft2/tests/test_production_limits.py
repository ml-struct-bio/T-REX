"""Planner resource guardrails are distinct from omitted upstream defaults."""
import pytest

from trex.backend_extensions import clear_backend_adapter_cache
from trex.capability_registry import default_registry, validate_config_delta
from trex_bindcraft2 import adapter


@pytest.mark.parametrize("key", ["max_trajectories", "sequence_candidates",
                                "number_of_final_designs", "design_recycles"])
def test_integer_transport_limit_is_not_a_reviewed_work_request(monkeypatch, key):
    monkeypatch.setenv("TREX_OFFICIAL_BINDER_DEFAULTS", "0")
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex_bindcraft2.adapter:create_adapter")
    clear_backend_adapter_cache()
    tool = default_registry().get("bindcraft2")
    assert not validate_config_delta(tool, {key: 2**31 - 1})[0]
    with pytest.raises(ValueError, match="range"):
        adapter._integers({key: 2**31 - 1})


def test_official_profile_also_bounds_accepted_design_goal(monkeypatch):
    monkeypatch.setenv("TREX_OFFICIAL_BINDER_DEFAULTS", "1")
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex_bindcraft2.adapter:create_adapter")
    clear_backend_adapter_cache()
    tool = default_registry().get("bindcraft2")
    assert not validate_config_delta(tool, {"number_of_final_designs": 2**31-1})[0]
    assert adapter._integers({}) == {}  # No hidden attempt/recycle cap.
