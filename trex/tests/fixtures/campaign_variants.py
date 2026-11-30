"""Fixtures and helpers that ``test_campaign_variants.py`` shares with other test modules."""

import json
import pytest
import yaml
from trex.campaign import variants
from trex.tests.fixtures.cd45_example import copy_example


#: A synthetic three-goal secondary list (ids of the shared goal vocabulary, neutral descriptions).
GOALS = [
    {"id": "ph_selectivity",
     "description": "Same-sequence target binding at pH 7.4 with no detectable binding at pH 6.0."},
    {"id": "mouse_cross_reactivity", "description": "Same-sequence binding to the mouse ortholog at pH 7.4."},
    {"id": "human_affinity",
     "description": "Improve human target binding affinity after the preceding secondary priorities."},
]


@pytest.fixture(autouse=True)
def arcrefine_backend(monkeypatch):
    """ArcRefine is an optional backend; the CD45 copies below select it explicitly."""
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex.arcrefine_adapter:backend")


def _campaign(tmp_path, variant, *, drop=()):
    """The CD45 example (SU-only) copied into ``tmp_path``, its run selecting the ArcRefine optimizer,
    with a variant section and the synthetic goal list as ``goals/goals.json``."""
    path = copy_example(tmp_path, absolute=True)
    raw = yaml.safe_load(path.read_text())
    raw["run"]["enabled_families"] = [f for f in [*raw["run"]["enabled_families"], "arcrefine"] if f not in drop]
    if variant is not None:
        raw["variant"] = variant
    (tmp_path / "goals").mkdir(exist_ok=True)
    (tmp_path / "goals" / "goals.json").write_text(json.dumps(GOALS))
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


#: Goals plus the one optimizer a structural definition selects without a pH contract.
GOALS_BOTH = {"selected": "target_goals",
              "target_goals": {"secondary_goals": "goals/goals.json", "optimizers": ["arcrefine"]}}
