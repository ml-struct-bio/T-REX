"""Installation profiles cannot set science-affecting variables the campaign never sets.

TREX_BINDCRAFT2_TARGET_PROFILE switches BindCraft2 to two-target design and
TREX_AF2_HOTSPOTS feeds the AF2 parser's hotspot fallback. Both are read directly
from the process environment and neither is owned by the campaign, so a value in an
installation profile would silently change design or site metrics.
"""
import pytest

from trex import campaign_entry as ce
from trex.tests.fixtures.campaign_entry_prepare_and_approve import definition, prepared_fixture  # noqa: F401 (fixtures)


@pytest.mark.parametrize("name,value", [
    ("TREX_BINDCRAFT2_TARGET_PROFILE", "/abs/human_mouse_targets.json"),
    ("TREX_AF2_HOTSPOTS", "A27,C82"),
])
def test_installation_cannot_set_science_affecting_variables(prepared_fixture, tmp_path, name, value):
    run_prepare, _, _ = prepared_fixture
    profile = tmp_path / "science.env"
    profile.write_text(f"TMPDIR=/tmp\n{name}={value}\n")
    with pytest.raises(ce.PrepareError, match=rf"run-owned variables \['{name}'\]"):
        run_prepare("bad_science_env", **{"--installation-profile": str(profile)})
    assert not (tmp_path / "runs/bad_science_env").exists()


def test_operational_installation_settings_remain_allowed():
    forbidden = ce.PREPARED_ENV | ce._execution_env_keys() | ce.UNAUTHORED_POLICY_ENV
    for name in ("TREX_NATIVE_CPU_THREADS",
                 "TREX_BINDCRAFT2_REPO", "TREX_BINDCRAFT2_PYTHON", "TREX_CLAUDE_PROXY_MODULE"):
        assert name not in forbidden and not name.startswith(ce.UNAUTHORED_POLICY_PREFIXES)
