"""Refuse green test results from a different editable T-REX checkout."""
import json
import os
import sys
from pathlib import Path

import pytest

from trex.tests.fixtures.cluster_paths import unavailable_cluster_paths

ROOT = Path(__file__).resolve().parents[2]
# Every reused ledger state is checked against its committed text (trex.execution.tranches.REUSE_CHECK_ENV).
os.environ.setdefault('TREX_CHECK_LEDGER_REUSE', '1')


def _origins():
    return {name: str(Path(module.__file__).resolve())
            for name, module in tuple(sys.modules.items())
            if (name == 'trex' or name.startswith('trex.')) and getattr(module, '__file__', None)}


def _check():
    origins = _origins()
    escaped = {name: path for name, path in origins.items() if not Path(path).is_relative_to(ROOT / 'trex')}
    if escaped:
        raise pytest.UsageError(f'T-REX imports escaped the tested checkout: {escaped}')
    return origins


# A test marked ``cluster_data`` reads recorded run outputs or target files on cluster storage. They
# exist on the cluster and are absent anywhere else (CI, a laptop), where the right outcome is
# "skipped", not "failed". The hooks below apply this to any unmounted cluster path
# (see trex/tests/fixtures/cluster_paths.py).


def _skip_if_cluster_storage_missing(item, outcome):
    """Skip a marked cluster-data test when its required storage is unmounted."""
    if item.get_closest_marker("cluster_data") is None:
        return
    excinfo = outcome.excinfo
    if excinfo is None or isinstance(excinfo[1], (AssertionError, pytest.fail.Exception,
                                                   pytest.skip.Exception)):
        return
    error = excinfo[1]
    missing = unavailable_cluster_paths([getattr(error, "filename", None), getattr(error, "filename2", None),
                                         str(error)])
    if missing:
        reason = f"cluster storage is not mounted on this host: {missing[0]}"
        if len(missing) > 1:
            reason += f" (+{len(missing) - 1} more)"
        try:  # report the test's own location rather than the hook's
            skip = pytest.skip.Exception(reason, _use_item_location=True)
        except TypeError:
            skip = pytest.skip.Exception(reason)
        outcome.force_exception(skip)


# ---------------------------------------------------------------------------------------------
# Campaign profile pairs. A campaign runs with a pair: the goal profile
# (TREX_CAMPAIGN_GOAL_PROFILE, default structural_campaign) and the canonical observation profile
# (TREX_CANONICAL_OBSERVATION_PROFILE, default derived from the goal). Only the pairs accepted by
# campaign_profiles.observation_for_goal(goal, observation) can be run; native_af2 is a library
# branch that no campaign selects. The fixtures below put a test on a valid pair (both variables
# set), and the guard fails any test that resolves an invalid pair during setup or call unless the
# test is marked @pytest.mark.native_library (it deliberately exercises the native_af2 branch).
# ---------------------------------------------------------------------------------------------
GOAL_ENV = "TREX_CAMPAIGN_GOAL_PROFILE"
OBSERVATION_ENV = "TREX_CANONICAL_OBSERVATION_PROFILE"


def _set_pair(monkeypatch, goal, observation):
    monkeypatch.setenv(GOAL_ENV, goal)
    monkeypatch.setenv(OBSERVATION_ENV, observation)
    return goal, observation


@pytest.fixture
def structural_campaign_profile(monkeypatch):
    """structural_campaign <-> canonical_af2_binder_aligned (the binder-aligned campaign pair)."""
    return _set_pair(monkeypatch, "structural_campaign", "canonical_af2_binder_aligned")


@pytest.fixture
def structural_target_aligned_profile(monkeypatch):
    """structural_campaign <-> canonical_af2_structural_target_aligned (the default campaign pair)."""
    return _set_pair(monkeypatch, "structural_campaign", "canonical_af2_structural_target_aligned")


@pytest.fixture(autouse=True)
def _fresh_chain_store():
    """Each test starts without chain-only structures stored by an earlier test (same content)."""
    from trex.foldseek_clusterer import clear_chain_store
    clear_chain_store()
    yield


@pytest.fixture
def target_frame_profile(monkeypatch):
    """target_frame_campaign <-> canonical_af2_target_aligned."""
    return _set_pair(monkeypatch, "target_frame_campaign", "canonical_af2_target_aligned")


def invalid_profile_pair(goal, observation):
    """Return why (goal, observation) is a pair no campaign can run, or None when it is valid."""
    from trex.campaign_profiles import observation_for_goal
    if observation == "native_af2":
        return "native_af2 is a library branch that no campaign selects"
    try:
        observation_for_goal(goal, observation)
    except (KeyError, ValueError) as error:
        return f"observation_for_goal rejects it ({type(error).__name__}: {error})"
    return None


_PAIR_GUARD = {"original": None, "wrapper": None, "scanned": set(), "violations": None}


def _install_pair_guard():
    """Wrap af2_protocol.selected_observation_profile wherever it is bound by name.

    Runtime code imports it lazily from the module (patched attribute) or, in
    output_parsers.af2_refilter and some test modules, by name at import time. Each trex module is
    scanned once; any binding of the original function is replaced by the recording wrapper.
    """
    import trex.af2_protocol as protocol
    import trex.output_parsers.af2_refilter  # noqa: F401  binds the name at import time
    if _PAIR_GUARD["original"] is None:
        original = protocol.selected_observation_profile

        def selected_observation_profile(*args, **kwargs):
            value = original(*args, **kwargs)
            violations = _PAIR_GUARD["violations"]
            if violations is not None:
                goal = os.environ.get(GOAL_ENV, "structural_campaign")
                reason = invalid_profile_pair(goal, value)
                if reason is not None:
                    violations.add(f"{goal}|{value} ({reason})")
            return value

        selected_observation_profile.__wrapped__ = original
        _PAIR_GUARD.update(original=original, wrapper=selected_observation_profile)
    original, wrapper = _PAIR_GUARD["original"], _PAIR_GUARD["wrapper"]
    for name, module in tuple(sys.modules.items()):
        if module is None or name in _PAIR_GUARD["scanned"]:
            continue
        if not (name == "trex" or name.startswith("trex.")):
            continue
        _PAIR_GUARD["scanned"].add(name)
        for attr, obj in tuple(vars(module).items()):
            if obj is original:
                setattr(module, attr, wrapper)


def _fail_on_invalid_pair(item, outcome, phase):
    """Fail a passing (or skipped) phase that resolved an invalid pair; keep an existing failure."""
    violations = _PAIR_GUARD["violations"]
    if not violations or item.get_closest_marker("native_library") is not None:
        return
    if outcome.excinfo is not None and not isinstance(outcome.excinfo[1], pytest.skip.Exception):
        return
    outcome.force_exception(pytest.fail.Exception(
        f"resolved a (goal, observation) profile pair no campaign can run during {phase}: "
        f"{sorted(violations)}. Put the test on a valid pair (conftest fixtures "
        "structural_campaign_profile / target_frame_profile) "
        "or mark it @pytest.mark.native_library if it deliberately exercises the native_af2 "
        "library branch.", pytrace=False))


def pytest_collection_finish(session):
    _install_pair_guard()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    _install_pair_guard()  # modules imported lazily by earlier tests
    _PAIR_GUARD["violations"] = set()
    outcome = yield
    _skip_if_cluster_storage_missing(item, outcome)
    _fail_on_invalid_pair(item, outcome, "setup")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _install_pair_guard()
    outcome = yield
    _skip_if_cluster_storage_missing(item, outcome)
    _fail_on_invalid_pair(item, outcome, "call")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    outcome = yield
    _PAIR_GUARD["violations"] = None


def pytest_sessionstart(session):
    # Unit tests must never read credentials inherited from a login shell.
    # Auth tests explicitly install synthetic values/files using monkeypatch.
    for name in ("TREX_CLAUDE_TOKEN_FILE", "CLAUDE_CODE_OAUTH_TOKEN",
                 "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"):
        os.environ.pop(name, None)
    import trex
    _check()


def pytest_sessionfinish(session, exitstatus):
    origins = _check()
    destination = os.environ.get('TREX_TEST_ORIGIN_REPORT')
    if destination:
        Path(destination).write_text(json.dumps({'root': str(ROOT), 'python': sys.executable,
            'exitstatus': exitstatus, 'module_origins': origins}, indent=2) + '\n')
