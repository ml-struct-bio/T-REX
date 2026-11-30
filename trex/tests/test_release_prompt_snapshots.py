"""The checked-in release prompt snapshots are the campaign-scoped render of their definitions."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("trex_docs_release_prompts", ROOT / "scripts" / "release_prompts.py")
release_prompts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_prompts)


@pytest.mark.parametrize("name", sorted(release_prompts.SNAPSHOTS))
def test_release_prompt_snapshot_equals_the_campaign_render(name):
    path = release_prompts.SNAPSHOT_DIR / f"{name}.txt"
    assert path.is_file() and path.read_bytes() == release_prompts.render(name).encode("utf-8"), (
        f"trex/tests/fixtures/snapshots/release/{name}.txt is stale; regenerate with {release_prompts.REGENERATE}")


def test_every_checked_in_release_snapshot_has_a_definition():
    assert sorted(p.stem for p in release_prompts.SNAPSHOT_DIR.glob("*.txt")) == sorted(release_prompts.SNAPSHOTS)


@pytest.mark.parametrize("name", sorted(release_prompts.SNAPSHOTS))
def test_rendered_roles_do_not_offer_removed_overlap_alerts(name):
    rendered = release_prompts.render(name)
    assert "CA overlaps" not in rendered
    assert "ca_overlap_pairs_below_3A" not in rendered


@pytest.mark.parametrize("name", sorted(release_prompts.SNAPSHOTS))
def test_rendered_roles_use_the_unified_method_context(name):
    rendered = release_prompts.render(name)
    assert "task_context.methods" in rendered
    assert "task_context.capabilities" not in rendered
    assert "Use shared method cards and CURRENT capabilities" not in rendered


@pytest.mark.parametrize("name", sorted(release_prompts.SNAPSHOTS))
def test_release_metadata_uses_current_public_profile_labels(name):
    rendered = release_prompts.render(name)
    profiles = next(line for line in rendered.splitlines() if line.startswith("Profiles:"))
    assert "_v1" not in profiles and "_v2" not in profiles
    labels = next(line for line in rendered.splitlines()
                  if line.startswith("Campaign context fields read (not prompt text): "))
    assert '"capabilities"' not in labels
    assert '"method_cards"' not in labels
