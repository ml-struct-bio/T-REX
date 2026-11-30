"""Publication prompt-catalog and cross-campaign-memory contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from trex.cross_campaign_memory import _load_memory
from trex.prompt_catalog import (
    build_prompt_catalog,
    render_prompt_catalog,
    runtime_prompt_metadata,
)
from trex.tests.fixtures.prompt_snapshots import pin_snapshot_discovery


def _memory_payload() -> dict:
    return {
        'schema': 'trex.cross-campaign-memory',
        "scope": {"historical_campaign_count": 2},
        "usage_contract": {"authority": "advisory"},
        "stable_core": {"entries": []},
        "contextual_design_memory": {"entries": []},
    }


def test_memory_metadata_reads_current_run_environment(
    tmp_path: Path, monkeypatch,
) -> None:
    memory_path = tmp_path / "memory.json"
    memory_path.write_text(json.dumps(_memory_payload()))
    _load_memory.cache_clear()
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    assert runtime_prompt_metadata()["cross_campaign_memory"] is None

    monkeypatch.setenv("TREX_CROSS_CAMPAIGN_MEMORY", str(memory_path))
    metadata = runtime_prompt_metadata()
    assert metadata["cross_campaign_memory"]["schema"] == "trex.cross-campaign-memory"
    assert metadata["cross_campaign_memory"]["projection_profile"] == "advisory_prior"
    assert "schema_version" not in metadata["cross_campaign_memory"]
    assert metadata["cross_campaign_memory"]["sha256"] == hashlib.sha256(
        memory_path.read_bytes()
    ).hexdigest()


def test_checked_in_prompt_snapshot_equals_runtime_catalog(
    monkeypatch,
) -> None:
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    pin_snapshot_discovery(monkeypatch)
    repository_root = Path(__file__).resolve().parents[2]
    expected = (repository_root / "trex" / "data" / "docs" / "all_prompts_snapshot.txt").read_text()

    assert render_prompt_catalog(("planner", "supervisor", "critic")) == expected


def test_prompt_catalog_distinguishes_available_and_campaign_roles(monkeypatch) -> None:
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    catalog = build_prompt_catalog()

    assert catalog["schema"] == 'trex.prompt-catalog'
    assert set(catalog["roles"]) == {"planner", "supervisor", "critic"}
    assert {
        role for role, item in catalog["roles"].items()
        if item["usage_scope"] == "campaign_llm"
    } == {"planner", "supervisor"}
    assert catalog["roles"]["critic"]["usage_scope"] == "standalone_optional_llm"
    for item in catalog["roles"].values():
        assert len(item["system_prompt_sha256"]) == 64
        assert item["system_prompt"]
        assert item["dynamic_user_prompt_builder"].startswith("def ")


@pytest.mark.parametrize("guard_enabled", [True, False, None])
def test_guard_configuration_does_not_enable_standalone_llm_critic(
    monkeypatch, guard_enabled,
) -> None:
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)

    # Omitted profile uses the agreed current structural campaign; Critic stays off.
    monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE", raising=False)
    metadata = runtime_prompt_metadata(critic_enabled=guard_enabled)

    assert metadata["schema"] == 'trex.prompt-catalog'
    assert metadata["deterministic_guard"] == {
        "enabled": False,
        "status": "removed_from_campaign",
    }
    assert set(metadata["roles"]) == {"planner", "supervisor"}
    assert "critic" not in metadata["roles"]

    # Campaign profiles: no Critic of any kind.
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    metadata = runtime_prompt_metadata(critic_enabled=guard_enabled)
    assert metadata["deterministic_guard"] == {
        "enabled": False,
        "status": "removed_from_campaign",
    }
    assert set(metadata["roles"]) == {"planner", "supervisor"}


def test_runtime_metadata_preserves_explicit_model_and_endpoint(monkeypatch) -> None:
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    metadata = runtime_prompt_metadata(
        model="test/model", base_url="http://example.invalid/v1",
        critic_enabled=True,
    )

    for item in metadata["roles"].values():
        assert item["call_configuration"]["model"] == "test/model"
        assert item["call_configuration"]["base_url"] == "http://example.invalid/v1"
    # A requested guard flag cannot enable Critic under the current common profile.
    assert metadata["deterministic_guard"] == {"enabled": False, "status": "removed_from_campaign"}


def test_runtime_metadata_preserves_catalog_defaults_and_prompt_identity(
    monkeypatch,
) -> None:
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    catalog = build_prompt_catalog()
    before = json.dumps(catalog, sort_keys=True)
    monkeypatch.setattr("trex.prompt_catalog.build_prompt_catalog", lambda: catalog)

    metadata = runtime_prompt_metadata(model="test/override", critic_enabled=True)

    assert json.dumps(catalog, sort_keys=True) == before
    for role, item in metadata["roles"].items():
        assert item["system_prompt_sha256"] == catalog["roles"][role]["system_prompt_sha256"]


@pytest.mark.parametrize("payload", [[], None, "not an object"])
def test_nonobject_memory_is_reported_as_an_input_error(tmp_path, monkeypatch, payload):
    from trex.cross_campaign_memory import cross_campaign_memory_prompt_audit
    path = tmp_path / "invalid-memory.json"
    path.write_text(json.dumps(payload))
    monkeypatch.setenv("TREX_CROSS_CAMPAIGN_MEMORY", str(path))
    audit = cross_campaign_memory_prompt_audit()
    assert audit["configured"] and not audit["loaded"] and not audit["selected_for_prompt"]
    assert "ValueError" in audit["load_error"]
    assert "trex.cross-campaign-memory JSON object" in audit["load_error"]


