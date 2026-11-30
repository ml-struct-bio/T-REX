"""Method/observation receipts bind declared closures that exclude the controller loop."""
import json
from pathlib import Path

import pytest

from trex.qualification import closure, receipts, scopes

REPO = Path(closure.__file__).resolve().parents[2]
CONTROLLER_SIDE = {"trex/controller.py", "trex/planner.py", "trex/supervisor.py", "trex/live_tick.py",
                   "trex/decision_context.py", "trex/llm/context_packing.py", "trex/reporting/view.py",
                   "trex/analysis.py", "trex/execution/tranche_controller.py"}


@pytest.mark.parametrize("family", sorted(scopes.BUILTIN_METHOD_ROOTS))
def test_builtin_method_closures_exclude_the_controller_loop(family):
    roots, data = scopes.method_scope(REPO, family)
    sources, record = receipts.bind(REPO, roots, data)
    assert "trex/native/launch.py" in sources
    assert not CONTROLLER_SIDE & set(sources)
    assert {entry.split(":", 1)[0] for entry in record["unresolved"]} <= receipts.PLUGIN_LOADER_MODULES
    assert len(sources) < 80


def test_plugin_method_closure_binds_the_package_and_generic_runtime():
    roots, data = scopes.method_scope(REPO, "pxdesign", plugin_packages=("trex-pxdesign",))
    sources, _ = receipts.bind(REPO, roots, data)
    assert {"trex/methods/adapters.py", "trex/methods/worker.py", "trex/native/launch.py"} <= set(sources)
    assert any(path.startswith("plugins/trex-pxdesign/src/") for path in sources)
    assert not any(path.startswith("plugins/trex-bindcraft2/") for path in sources)
    assert not CONTROLLER_SIDE & set(sources)


#: Controller, LLM, decision-context, planner/supervisor, reporting and tranche-controller
#: code: none of it determines native behaviour, so no method receipt may bind it.
NON_NATIVE_FILES = {"trex/controller.py", "trex/live_tick.py", "trex/prompts.py", "trex/prompt_catalog.py",
                    "trex/prompt_resources.py", "trex/critic.py", "trex/critic_guard.py",
                    "trex/decision_context.py", "trex/decision_memory.py", "trex/decision_dependencies.py",
                    "trex/decision_rule_profiles.py", "trex/planner.py", "trex/supervisor.py",
                    "trex/execution/tranche_controller.py"}
NON_NATIVE_PACKAGES = ("trex/llm/", "trex/reporting/", "trex/tick/")


def _declared_method_scopes():
    """Every built-in family plus every plugin family its package registers as a trex backend."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    declared = [(family, ()) for family in sorted(scopes.BUILTIN_METHOD_ROOTS)]
    for project in sorted(REPO.glob("plugins/*/pyproject.toml")):
        entry_points = tomllib.loads(project.read_text())["project"].get("entry-points", {})
        declared += [(family, (project.parent.name,)) for family in sorted(entry_points.get("trex.backends", {}))]
    return declared


@pytest.mark.slow
def test_no_method_closure_contains_controller_llm_or_reporting_code():
    declared = _declared_method_scopes()
    assert {"bindcraft2", "esmfold2_design", "pxdesign"} <= {family for family, packages in declared if packages}
    leaks = {}
    for family, packages in declared:
        roots, data = scopes.method_scope(REPO, family, plugin_packages=packages)
        files = closure.compute(REPO, roots, data=data).files
        found = sorted(path for path in files if path in NON_NATIVE_FILES or path.startswith(NON_NATIVE_PACKAGES))
        if found:
            leaks[family] = found
    assert leaks == {}


#: Observation receipts bind the observation modules, never the controller loop either.
NON_OBSERVATION_FILES = NON_NATIVE_FILES | {"trex/execution/campaign_runtime.py"}


@pytest.mark.parametrize("protocol_id", sorted(scopes.OBSERVATION_ROOTS))
def test_no_observation_closure_contains_controller_llm_or_reporting_code(protocol_id):
    roots, data = scopes.observation_scope(REPO, protocol_id)
    files = closure.compute(REPO, roots, data=data).files
    assert "trex/observations/protocols.py" in files
    assert sorted(path for path in files
                  if path in NON_OBSERVATION_FILES or path.startswith(NON_NATIVE_PACKAGES)) == []


def test_every_registered_builtin_method_has_a_scope():
    index = json.loads((REPO / "trex/data/config/methods/index.json").read_text())
    families = index.get("families") or index.get("methods") or index
    names = [entry if isinstance(entry, str) else entry.get("family") for entry in families]
    plugin_only = {family for family, packages in _declared_method_scopes() if packages}
    missing = [name for name in names if name and name not in scopes.BUILTIN_METHOD_ROOTS and name not in plugin_only]
    assert missing == []


@pytest.mark.parametrize("protocol_id", sorted(scopes.OBSERVATION_ROOTS))
def test_observation_closures_bind_without_unresolved_imports(protocol_id):
    roots, data = scopes.observation_scope(REPO, protocol_id)
    sources, record = receipts.bind(REPO, roots, data)
    assert set(protocol_root.replace(".", "/") for protocol_root in roots if protocol_root.startswith("trex.")) <=\
        {path[:-3] if path.endswith(".py") else path for path in sources} |\
        {path[:-12] for path in sources if path.endswith("/__init__.py")}
    assert {entry.split(":", 1)[0] for entry in record["unresolved"]} <= receipts.PLUGIN_LOADER_MODULES


def test_closure_receipt_verification_detects_changes_inside_but_not_outside(tmp_path):
    for relative, text in {"trex/__init__.py": "", "trex/native/__init__.py": "",
                           "trex/native/launch.py": "from . import gpu\n", "trex/native/gpu.py": "X = 1\n",
                           "trex/controller.py": "from trex.native import launch\n"}.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    sources, record = receipts.bind(tmp_path, ["trex.native.launch"])
    receipt = {"native_sources": sources, "source_closure": record}
    (tmp_path / "trex/controller.py").write_text("# unrelated scheduling edit\n")
    receipts.verify_closure(receipt, sources_key="native_sources", repo_root=tmp_path)
    (tmp_path / "trex/native/gpu.py").write_text("X = 2\n")
    with pytest.raises(ValueError, match="Native adapter source differs"):
        receipts.verify_closure(receipt, sources_key="native_sources", repo_root=tmp_path)
    (tmp_path / "trex/native/gpu.py").write_text("X = 1\n")
    with pytest.raises(ValueError, match="differ from the recorded source closure"):
        receipts.verify_closure({**receipt, "native_sources": {}}, sources_key="native_sources", repo_root=tmp_path)
