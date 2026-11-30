"""One SU-only / target-goals switch in the CD45 example's campaign.yaml; prepare derives the rest."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import yaml

from trex import campaign_entry as ce
from trex.campaign import variants
from trex.campaign_objective import secondary_goals
from trex.tests.fixtures.cd45_example import copy_example

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("secondary_builder", ROOT / "scripts/prepare_secondary_definition.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


from trex.tests.fixtures.campaign_variants import GOALS, arcrefine_backend, _campaign, GOALS_BOTH  # noqa: F401


@pytest.mark.parametrize("section, message", [
    ({"selected": "both"}, "selected"), ({"selected": "su_only", "extra": 1}, "accepts only"),
    ({"selected": "target_goals"}, "secondary_goals"),
    ({"selected": "target_goals", "target_goals": {"secondary_goals": "g.json", "optimizers": ["x"]}}, "optimizers"),
    ({"selected": "target_goals", "target_goals": {"secondary_goals": "g.json",
                                                   "optimizers": ["arcrefine", "arcrefine"]}}, "optimizers"),
])
def test_variant_section_is_validated(section, message):
    with pytest.raises(ValueError, match=message):
        variants.parse(section)


def test_no_variant_section_loads_the_yaml_itself(tmp_path):
    path = _campaign(tmp_path, None)
    assert variants.materialize(path) == path.resolve()


def test_target_goals_derives_what_the_authoring_helper_derives(tmp_path):
    path = _campaign(tmp_path, GOALS_BOTH)
    definition = ce.load_definition(path)
    assert definition.yaml_path.parent == tmp_path.resolve() and definition.yaml_path != path.resolve()
    assert {"arcrefine"} <= set(definition.methods)
    assert secondary_goals(json.loads(definition.context_path.read_text())) == GOALS
    assert definition.campaign.variant is None  # the derived YAML carries no switch of its own
    helper = ce.load_definition(builder.prepare(path, tmp_path / "helper", goals=GOALS,
                                                optimizers=["arcrefine"]))
    names = ("campaign_config", "context", "template_id")  # a structural template is named after its campaign
    assert {k: v for k, v in definition.template.items() if k not in names} ==\
        {k: v for k, v in helper.template.items() if k not in names}
    assert json.loads(definition.context_path.read_text()) == json.loads(helper.context_path.read_text())
    record = json.loads(definition.yaml_path.with_name(
        definition.yaml_path.name.replace(".yaml", ".derivation.json")).read_text())
    assert record["selection"]["optimizers"] == ["arcrefine"]
    assert record["selection"]["secondary_goal_ids"] == [g["id"] for g in GOALS]


def test_materialization_is_content_addressed(tmp_path):
    path = _campaign(tmp_path, GOALS_BOTH)
    first = variants.materialize(path)
    stamp = first.stat().st_mtime_ns
    assert variants.materialize(path) == first and first.stat().st_mtime_ns == stamp
    (tmp_path / "goals" / "goals.json").write_text(json.dumps(GOALS[:1]))
    assert variants.materialize(path) != first  # a changed goal list is a different definition


def test_flipping_the_one_switch_selects_the_su_only_definition(tmp_path):
    goals = ce.load_definition(_campaign(tmp_path, GOALS_BOTH))
    su_only = ce.load_definition(_campaign(tmp_path, {**GOALS_BOTH, "selected": "su_only"}))
    assert not set(variants.OPTIMIZERS) & set(su_only.campaign.run.enabled_families)
    assert not set(variants.OPTIMIZERS) & set(su_only.methods)
    assert secondary_goals(json.loads(su_only.context_path.read_text())) == []
    assert goals.campaign.run.max_wall_hours == su_only.campaign.run.max_wall_hours
    assert goals.campaign.execution.automatic_observation == su_only.campaign.execution.automatic_observation


def test_su_only_base_without_optimizers_is_used_as_written(tmp_path):
    path = _campaign(tmp_path, {"selected": "su_only"}, drop=variants.OPTIMIZERS)
    assert variants.materialize(path) == path.resolve()


def _with_goals_context(path):
    """The campaign at ``path`` re-pointed at a copy of its context that declares the synthetic goals."""
    raw = yaml.safe_load(path.read_text())
    context = json.loads((path.parent / raw["memory"]["target_context_path"]).read_text())
    context["objectives"]["secondary_goals"] = GOALS
    goals_context = path.parent / "goals.context.json"
    goals_context.write_text(json.dumps(context))
    raw["memory"]["target_context_path"] = str(goals_context)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


@pytest.mark.parametrize("drop", [(), variants.OPTIMIZERS])
def test_both_su_only_branches_require_an_su_only_context(tmp_path, drop):
    """With or without goal optimizers to remove, su_only refuses a goals context."""
    path = _with_goals_context(_campaign(tmp_path, {"selected": "su_only"}, drop=drop))
    with pytest.raises(ValueError, match="SU-only target context"):
        variants.materialize(path)
    with pytest.raises(ce.PrepareError, match="SU-only target context"):
        ce.load_definition(path)


def test_the_authoring_helper_needs_an_explicit_goal_list(tmp_path):
    """There is no packaged default goal list: deriving without goals is refused."""
    with pytest.raises(ValueError, match="explicit secondary-goal list"):
        builder.prepare(copy_example(tmp_path / "cd45", absolute=True), tmp_path / "helper")


def test_the_derivation_code_is_part_of_the_cache_key(tmp_path, monkeypatch):
    """Derived files made by other derivation code are never reused."""
    assert {"campaign/variants.py", "proton/geometry_admission.py", "proton/profiles.py",
            "observations/protocols.py", "methods/observation_specs.py",
            "data/config/trex/observation_protocols_v2.json"} <= set(
        variants.DERIVATION_CODE)
    assert all((ROOT / "trex" / name).is_file() for name in variants.DERIVATION_CODE)
    path = _campaign(tmp_path, GOALS_BOTH)
    first = variants.materialize(path)
    monkeypatch.setattr(variants, "_derivation_code_sha256", lambda: "0" * 64)
    second = variants.materialize(path)
    assert second != first and second.is_file()


@pytest.mark.parametrize("base, selected, expected", [
    ("cd45-opus-suonly-fast-protenix-run1", "target_goals", "cd45-opus-goals-fast-protenix-run1"),
    ("cd45-opus-suonly-fast-protenix-run1", "su_only", "cd45-opus-suonly-fast-protenix-run1"),
    ("cd45-first-run", "target_goals", "cd45-first-run-goals"),
])
def test_derived_run_is_named_after_the_selected_variant(tmp_path, base, selected, expected):
    """No '-suonly-...-secondary' name for a derived goals definition."""
    path = _campaign(tmp_path, {**GOALS_BOTH, "selected": selected})
    raw = yaml.safe_load(path.read_text())
    raw["name"] = base
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    definition = ce.load_definition(path)
    assert definition.yaml_path != path.resolve()  # a derived definition (su_only removes the optimizers)
    assert definition.campaign.name == expected


@pytest.mark.parametrize("selected", ["su_only", "target_goals"])
def test_a_variant_yaml_inside_the_checkout_is_refused_before_writing(tmp_path, monkeypatch, selected):
    """Derived files would leave the checkout dirty; refuse with the copy-outside instruction."""
    path = _campaign(tmp_path, {**GOALS_BOTH, "selected": selected})
    monkeypatch.setattr(ce, "REPO_ROOT", tmp_path.resolve())  # the campaign directory is "the checkout"
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(ce.PrepareError, match="inside the source checkout.*outside the checkout"):
        ce.load_definition(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == before  # no derived file was written
    plain = tmp_path / "plain"
    plain.mkdir()
    no_variant = _campaign(plain, None)
    assert variants.materialize(no_variant) == no_variant.resolve()  # nothing derived, nothing refused


def test_target_goals_needs_an_su_only_base(tmp_path):
    path = _campaign(tmp_path, GOALS_BOTH)
    derived = variants.materialize(path)
    raw = yaml.safe_load(derived.read_text())
    raw["variant"] = GOALS_BOTH
    again = tmp_path / "again.yaml"
    again.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="SU-only"):
        variants.materialize(again)


def test_structural_definition_preserves_goal_only_and_accepts_explicit_optimizer(tmp_path):
    study = tmp_path / "study"
    shutil.copytree(ROOT / "examples/publication_campaign", study)
    (study / "goals").mkdir(exist_ok=True)
    (study / "goals" / "goals.json").write_text(json.dumps(GOALS))
    path = study / "campaign.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["variant"] = {"selected": "target_goals",
                      "target_goals": {"secondary_goals": "goals/goals.json"}}
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    derived = yaml.safe_load(variants.materialize(path).read_text())
    context = json.loads((study / derived["memory"]["target_context_path"]).read_text())
    goals = json.loads((study / "goals/goals.json").read_text())
    assert context["objectives"]["secondary_goals"] == goals
    assert derived["run"]["enabled_families"] == raw["run"]["enabled_families"]
    assert "variant" not in derived
    raw["variant"]["target_goals"]["optimizers"] = ["arcrefine"]
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    optimized = yaml.safe_load(variants.materialize(path).read_text())
    assert optimized['run']['enabled_families'] == [*raw['run']['enabled_families'], 'arcrefine']
