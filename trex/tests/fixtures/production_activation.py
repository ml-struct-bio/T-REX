"""Fixtures and helpers that ``test_production_activation.py`` shares with other test modules."""

import json
import pytest
from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.execution import production


# Production families are resolved against the campaign-profile
# allowlist, and launch.enabled_families must equal the configured methods plus
# the canonical evaluator closure. A built-in fixture family keeps the
# activation tests independent of plugin installation.
FAMILY = "proteinmpnn_redesign"


ENABLED = [FAMILY, "structure_refilter"]


@pytest.fixture
def activation(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    source = tmp_path / "source"
    (source / "trex").mkdir(parents=True)
    (source / "trex" / "fixture.py").write_text("# fixture only\n")
    def write(name, body):
        path = tmp_path / name
        path.write_text(json.dumps(body))
        return {"path": str(path), "sha256": file_sha256(path)}
    method = write("method.json", {"status": "qualified", "method_family": FAMILY,
        "native_sources": {"trex/fixture.py": "fixture"}, "runtime_files": {"fixture": "fixture"}})
    config = {"mode": production.PRODUCTION_MODE, "total_gpu_h": 1., "canonical_evaluation_attempt_cap_s": 90,
              "campaign": {"capabilities": {FAMILY: {"qualification_receipt": method["path"],
                    "qualification_sha256": method["sha256"]}},
                    "observation_protocols": {"L": {"kind": "af2_refold"}}}}
    receipt = {"schema": "trex.production-activation.v1", "status": "reviewed_for_bounded_production",
               "config_sha256": digest(config), "runtime_source_profile": production.RUNTIME_SOURCE_PROFILE,
               "source_files": production.source_files(source),
               "launch": {"worker_gpus": ["0"], "max_wall_h": 1., "llm_model": "fixture-model",
                          "enabled_families": list(ENABLED)},
               "acceptance": {k: write(k + ".json", {"status": "passed"})
                              for k in ("af2_refold", "tranche_restart", "de_novo_feedback")}}
    def freeze():
        receipt["config_sha256"] = digest({k:v for k,v in config.items() if k != "production_activation"})
        config["production_activation"] = write("activation.json", receipt)
    freeze()
    return config, receipt, source, write, freeze
