"""A target-context claim must name goals the campaign defines; an unknown goal ID fails profile/prepare."""
import json

import pytest
import yaml

from trex import campaign_entry as ce
from trex.campaign import variants
from trex.tests.fixtures.campaign_variants import GOALS, GOALS_BOTH, _campaign, arcrefine_backend  # noqa: F401

KNOWN = GOALS[0]["id"]


def _with_claim(path, goal_ids):
    raw = yaml.safe_load(path.read_text())
    context_path = path.parent / raw["memory"]["target_context_path"]
    context = json.loads(context_path.read_text())
    context["claims"].append({"id": "goal_scoped", "scope": "campaign_configuration", "goal_ids": goal_ids,
                              "text": "Background for one goal."})
    context_path.write_text(json.dumps(context))
    return path


@pytest.mark.parametrize("variant", [GOALS_BOTH, {**GOALS_BOTH, "selected": "su_only"}, None])
def test_claim_naming_an_undefined_goal_is_rejected(tmp_path, variant):
    path = _with_claim(_campaign(tmp_path, variant, drop=() if variant else variants.OPTIMIZERS),
                       [KNOWN, "no_such_goal"])
    with pytest.raises(ValueError, match=r"claim 'goal_scoped': \[[^]]*'no_such_goal'"):
        variants.check_claim_goal_ids(path)
    with pytest.raises(ce.PrepareError, match="no secondary goal of this campaign defines"):
        ce.load_definition(path)


@pytest.mark.parametrize("selected", ["target_goals", "su_only"])
def test_claim_of_a_variant_goal_is_accepted_whichever_variant_is_selected(tmp_path, selected):
    path = _with_claim(_campaign(tmp_path, {**GOALS_BOTH, "selected": selected}), [KNOWN])
    variants.check_claim_goal_ids(path)
    claims = json.loads(ce.load_definition(path).context_path.read_text())["claims"]
    assert "goal_scoped" in {claim["id"] for claim in claims}


def test_claim_without_a_variant_needs_a_context_goal(tmp_path):
    path = _with_claim(_campaign(tmp_path, None, drop=variants.OPTIMIZERS), [KNOWN])
    with pytest.raises(ce.PrepareError, match="defined goals: none"):
        ce.load_definition(path)
