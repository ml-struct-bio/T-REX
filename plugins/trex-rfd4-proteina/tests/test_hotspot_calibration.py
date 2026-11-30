"""CPU tests of the calibration script's metrics and pre-registered decision rule."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("hotspot_calibration", HERE.parent / "scripts" / "hotspot_calibration.py")
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)
from test_rfd4_contract import pdb  # noqa: E402
from trex.methods.contracts import target_identity  # noqa: E402

RULES = ("exposed_sidechain", "terminal_sidechain", "whole_residue")


def _target(tmp_path, coverages, af2=None, reference=None):
    """A calibration folder whose per-design coverages are injected; af2: {arm: [strict booleans]}."""
    arms = list(coverages)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "calibration.json").write_text(json.dumps({"arms": arms}))
    strict = {"pLDDT": 95.0, "iPAE": 0.1, "binder_scRMSD": 1.0}
    weak = {"pLDDT": 50.0, "iPAE": 0.5, "binder_scRMSD": 5.0}
    for arm in arms:
        for i, ok in enumerate((af2 or {}).get(arm, [])):
            folder = tmp_path / arm / "af2" / f"{i:04d}"
            folder.mkdir(parents=True)
            (folder / "measured.json").write_text(json.dumps({"index": i, "axes": strict if ok else weak}))
    return tmp_path


@pytest.fixture
def rows(monkeypatch):
    table = {}

    def fake(root):
        values = table[(root.parent.name, root.name)]
        return {i: {"index": i, "published": True, "coverage": v, "obedience": None} for i, v in enumerate(values)}
    monkeypatch.setattr(calibration, "_design_rows", fake)
    return table


def _analyze(paths, tmp_path, capsys):
    report = tmp_path / "report.json"
    calibration.analyze(type("A", (), {"out": [str(p) for p in paths], "report": str(report)})())
    capsys.readouterr()
    return json.loads(report.read_text())["decision"]


def test_clear_winner_on_every_target(tmp_path, rows, capsys):
    t1, t2 = tmp_path / "target1", tmp_path / "target2"
    for t in (t1, t2):
        _target(t, {r: None for r in RULES} | {"upstream_reference": None})
        for arm in RULES + ("upstream_reference",):
            rows[(t.name, arm)] = [1.0] * 40 if arm == "terminal_sidechain" else [0.6, 0.7] * 20
    decision = _analyze([t1, t2], tmp_path, capsys)
    assert decision == {"default": "terminal_sidechain",
                        "basis": "highest coverage on every target; paired CI excludes 0"}


def test_disagreement_falls_back_to_exposed(tmp_path, rows, capsys):
    t1, t2 = tmp_path / "a", tmp_path / "b"
    for t, best in ((t1, "terminal_sidechain"), (t2, "whole_residue")):
        _target(t, {r: None for r in RULES})
        for arm in RULES:
            rows[(t.name, arm)] = [1.0] * 40 if arm == best else [0.5] * 40
    assert _analyze([t1, t2], tmp_path, capsys)["default"] == "exposed_sidechain"


def test_reference_sanity_check_stops_the_choice(tmp_path, rows, capsys):
    t1 = _target(tmp_path / "pdl1", {r: None for r in RULES} | {"upstream_reference": None})
    for arm in RULES:
        rows[("pdl1", arm)] = [0.9] * 10
    rows[("pdl1", "upstream_reference")] = [0.2] * 10
    assert _analyze([t1], tmp_path, capsys)["default"] is None


def test_af2_guard_returns_to_the_user(tmp_path, rows, capsys):
    t1 = _target(tmp_path / "a", {r: None for r in RULES},
                 af2={"terminal_sidechain": [False] * 4, "exposed_sidechain": [True] * 4, "whole_residue": [True] * 4})
    for arm in RULES:
        rows[("a", arm)] = [1.0] * 40 if arm == "terminal_sidechain" else [0.3] * 40
    decision = _analyze([t1], tmp_path, capsys)
    assert decision["default"] is None and "AF2 guard" in decision["basis"]


def test_af2_observation_keys_are_converted_to_strict_axes():
    axes = calibration.canonical_axes({"plddt": 0.95, "i_pae": 0.1, "binder_scrmsd_ca": 1.0, "iptm": 0.8})
    assert axes == {"pLDDT": 95.0, "iPAE": 0.1, "binder_scRMSD": 1.0}
    assert calibration._strict(axes) is True


def test_strict_uses_canonical_axes():
    assert calibration._strict({"pLDDT": 95.0, "iPAE": 0.1, "binder_scRMSD": 1.0}) is True
    assert calibration._strict({"plddt": 0.95, "i_pae": 0.1, "binder_scrmsd_ca": 1.0}) is False  # raw keys rejected


def test_contacts_count_hotspot_residues_within_4p5_angstrom(tmp_path):
    from trex.methods.contracts import canonical_pdb
    raw = pdb(tmp_path / "raw.pdb", chains=(("A", "AGSYL", 25),), binder="L" * 60, binder_chain="B")
    target = target_identity(raw, "A")
    canonical = tmp_path / "complex.pdb"
    canonical_pdb(raw, canonical, target, "L" * 60)
    task = {"target": target, "hotspots_author": ["A28", "A25"]}
    # Binder chain B lies 12 A from chain A's backbone; only the long TYR (A28) side chain reaches it.
    coverage, obedience = calibration._contacts(canonical, task, {"A28": ["OH"], "A25": ["CB"]})
    assert coverage == 0.5 and obedience == 0.5


def test_exact_tie_at_the_top_is_no_leader(tmp_path, rows, capsys):
    t1, t2 = tmp_path / "a", tmp_path / "b"
    for t in (t1, t2):
        _target(t, {r: None for r in RULES})
    for arm in RULES:  # target a: two rules tie at the top; target b: terminal wins clearly
        rows[("a", arm)] = [1.0] * 40 if arm in ("terminal_sidechain", "whole_residue") else [0.5] * 40
        rows[("b", arm)] = [1.0] * 40 if arm == "terminal_sidechain" else [0.5] * 40
    decision = _analyze([t1, t2], tmp_path, capsys)
    assert decision == {"default": "exposed_sidechain", "basis": "no measurable difference (tie-break)"}


def test_fewer_than_two_rule_arms_is_refused(tmp_path, rows, capsys):
    t1 = _target(tmp_path / "a", {"terminal_sidechain": None, "upstream_reference": None})
    rows[("a", "terminal_sidechain")] = rows[("a", "upstream_reference")] = [1.0] * 4
    with pytest.raises(ValueError, match="at least two rule arms"):
        _analyze([t1], tmp_path, capsys)


def test_rules_are_compared_with_the_upstream_reference(tmp_path, rows, capsys):
    t1 = _target(tmp_path / "pdl1", {r: None for r in RULES} | {"upstream_reference": None})
    for arm in RULES:
        rows[("pdl1", arm)] = [0.6] * 10
    rows[("pdl1", "upstream_reference")] = [0.8] * 10
    report = tmp_path / "report.json"
    calibration.analyze(type("A", (), {"out": [str(t1)], "report": str(report)})())
    capsys.readouterr()
    versus = json.loads(report.read_text())["targets"][str(t1)]["coverage_minus_upstream_reference"]
    assert set(versus) == set(RULES)
    assert all(abs(v["mean"] + 0.2) < 1e-9 and v["ci95"] == [pytest.approx(-0.2), pytest.approx(-0.2)]
               for v in versus.values())
