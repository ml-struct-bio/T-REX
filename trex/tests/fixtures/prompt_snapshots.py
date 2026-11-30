"""Render checked-in prompt snapshots with the plugin discovery their generator pins."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def snapshot_discovery() -> dict[str, str]:
    """``SNAPSHOT_DISCOVERY`` of scripts/all_prompts.py (the snapshot generator)."""
    spec = importlib.util.spec_from_file_location("trex_docs_all_prompts", ROOT / "scripts" / "all_prompts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.SNAPSHOT_DISCOVERY)


def pin_snapshot_discovery(monkeypatch) -> None:
    """Make rendering independent of which backend plugins happen to be installed."""
    for name, value in snapshot_discovery().items():
        monkeypatch.setenv(name, value)
