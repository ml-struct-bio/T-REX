"""Fixtures and helpers that ``test_official_default_parity.py`` shares with other test modules."""

import json


def _launch_receipt(tmp_path, monkeypatch, family, config_delta):
    """The Complexa launch receipt the controller writes (Popen stubbed; nothing runs)."""
    from trex import controller
    from trex.campaign.runtime.paths import RuntimePaths
    from trex.tests.fixtures.evidence_methods import candidate

    class _Proc:
        pid = 0

    monkeypatch.setattr(controller.subprocess, "Popen", lambda *a, **k: _Proc())
    python = tmp_path / "complexa/bin/python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("fixture")
    paths = RuntimePaths(*(tmp_path / name for name in (
        "repo", "external", "complexa", "legacy", "complexa/bin/python", "bg", "bgbin", "bgcache")))
    out = tmp_path / f"out_{family}_{len(list(tmp_path.glob('out_*')))}"
    controller._exec_complexa_async(candidate(family, config_delta=config_delta), out, "T", "r", "0",
                                    runtime_paths=paths)
    return json.loads((out / "launch_configuration.json").read_text())
