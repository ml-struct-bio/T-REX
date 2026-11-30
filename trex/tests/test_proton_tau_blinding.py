"""Failure boundaries of tau blinding: policy, withheld rows, freeze binding and temporal-status derivation."""
import copy
import json
from types import SimpleNamespace

import pytest

from trex.identity import digest
from trex.proton import blinding
from trex.proton.contracts import arm_key, paired_arms
from trex.tests.fixtures.ledger_shim import DictLedger

from trex.tests.fixtures.proton_tau_blinding import (  # noqa: F401
    GROUP,
    ORIGIN,
    ref,
    block_state,
    complete_all,
    ENABLED,
    configured,
)


def test_policy_defaults_off_unless_enabled_and_explicit_config():
    """Each of blinding and calibration is off unless the config enables it, for every profile."""
    for profile in ("canonical_af2_binder_aligned", "canonical_af2_target_aligned"):
        default = blinding.policy({"proton": {}}, profile)
        assert default["enabled"] is False and default["source"] == "default_off"
        assert default["calibration_panel"]["enabled"] is False and default["defaults"] == blinding.DEFAULTS
    target_frame = blinding.policy({"proton": {"prospective_tau_blinding": True}}, "canonical_af2_target_aligned")
    assert target_frame["enabled"] and target_frame["source"] == "config" and not target_frame["calibration_panel"]["enabled"]
    both = blinding.policy({"proton": ENABLED}, "canonical_af2_binder_aligned")
    assert both["enabled"] and both["calibration_panel"]["enabled"]
    panel = blinding.policy({"proton": {"tau_calibration": {"lambda0_solver_seeds": [0]}}}, "canonical_af2_binder_aligned")
    assert panel["calibration_panel"]["lambda0_solver_seeds"] == [0]
    assert panel["calibration_panel"]["dispatched_seeds"] == [1, 2]
    for bad in ({"prospective_tau_blinding": "yes"}, {"tau_calibration": {"lambda0_solver_seeds": [2]}},
                {"tau_calibration": {"lambda0_solver_seeds": []}}, {"tau_calibration": {"other": 1}},
                {"tau_calibration": {"enabled": 1}}):
        with pytest.raises(ValueError):
            blinding.policy({"proton": bad}, "canonical_af2_binder_aligned")


def test_policy_is_frozen_on_resume_and_exposure_before_policy_is_recorded():
    ledger = configured()
    blinding.configure(ledger, {"proton": ENABLED}, "canonical_af2_binder_aligned")  # same policy: idempotent
    with pytest.raises(ValueError, match="Cannot change the frozen"):
        blinding.configure(ledger, {"proton": {"prospective_tau_blinding": False}}, "canonical_af2_binder_aligned")
    late = block_state()
    complete_all(late)
    resumed = configured(state=late)  # results existed (visible) before the policy was recorded
    state = resumed.read()
    assert len(state["ph_tau_blinding"]["exposed_before_policy"]) == 6
    assert blinding.status_of(state) == "inactive_lambda_positive_L_visible_before_policy"
    assert not blinding.view(state)["active"] and blinding.exposures(state)


def test_only_lambda_positive_results_are_withheld_and_shared_lambda0_results_stay_visible():
    ledger = configured(state=block_state(shared_lambda_positive=True))
    ledger._mutate("complete", {}, complete_all)
    state = ledger.read()
    current = blinding.view(state)
    assert current["active"] and "o0" not in current["obligations"]  # shared with the lambda0 arm
    assert current["obligations"] == {"o3", "o4", "o5", "o6", "o7"}
    assert current["groups"][GROUP]["L_complete"] == 6 and current["groups"][GROUP]["offered"] == 6
    row = lambda bins, parents=(): SimpleNamespace(bins=bins, parent_ids=list(parents))  # noqa: E731
    assert blinding.withheld(current, row({"tranche_obligation_id": "o5"}))
    assert blinding.withheld(current, row({}, ["tranche_L_o6_a2"]))  # an accounting/failure row of an attempt
    assert not blinding.withheld(current, row({"tranche_obligation_id": "o1"}))  # lambda0
    assert not blinding.withheld(current, row({"tranche_obligation_id": "c1"}))  # core
    # Advisory observations of a lambda>0 arm (native input or its L row) are withheld; calibration repeats never.
    state["advisory_observations"] = {
        "obs_native": {"kind": "complex_prediction", "input_ref": ref("native7")},
        "obs_L": {"kind": 'mouse_refold', "input_ref": ref("L_o7")},
        "obs_lambda0": {"kind": "complex_prediction", "input_ref": ref("native1"), "molecule_key": digest("m1")},
        "cal": {"kind": blinding.CALIBRATION_KIND, "input_ref": ref("native7")}}
    current = blinding.view(state)
    # obs_lambda0 shares nothing with a blinded arm; matching is by input and by blinded molecule.
    assert current["observations"] == {"obs_native", "obs_L"}
    assert blinding.withheld(current, row({"observation_id": "obs_L"}))
    assert blinding.withheld(current, row({}, ["tranche_obs_obs_native_a1"]))
    visible = blinding.visible_observation_state(state, current)
    assert set(visible["advisory_observations"]) == {"obs_lambda0", "cal"}


def test_core_reference_to_a_claimed_lambda_positive_obligation_never_unblinds_it():
    """A later core batch offering the same molecule only references the lambda>0
    obligation (shared/alternate pose); the result stays blinded and is no exposure."""
    state = block_state()
    state["batches"]["core2"] = {"final_rows": [{"source_ref": ref("core2"), "selection": "alternate_pose"}],
                                 "observation_ids": ["o5"]}
    ledger = configured(state=state)
    ledger._mutate("complete", {}, complete_all)
    current = blinding.view(ledger.read())
    assert "o5" in current["obligations"] and not blinding.exposures(ledger.read())
    state = ledger.read()
    state["obligations"]["o5"]["molecule_key"] = digest("m5")
    state["advisory_observations"] = {"r": {"kind": "complex_prediction", "input_ref": ref("elsewhere"),
                                            "molecule_key": digest("m5")}}
    assert blinding.view(state)["observations"] == {"r"}  # same blinded molecule through another input


def test_freeze_before_policy_stub_never_blocks_a_resume_and_prose_changes_are_allowed():
    """A freeze stub written before any policy never blocks a resume; prose changes are allowed."""
    plain = DictLedger(copy.deepcopy(block_state()))
    bind(plain)  # a freeze made before any policy was recorded writes an inactive stub
    blinding.configure(plain, {"proton": ENABLED}, "canonical_af2_binder_aligned")  # the controller resumes: no raise
    state = plain.read()
    assert state["ph_tau_blinding"]["policy"]["source"] == "not_recorded_before_freeze"
    assert state["ph_tau_blinding"]["policy_requested_after_freeze"]["enabled"] is True
    assert blinding.status_of(state) == "disabled_by_policy" and not blinding.view(state)["active"]
    from trex.proton import tau_calibration
    adapter = SimpleNamespace(config={"proton": {"limits": {}}}, ledger=plain, archive=SimpleNamespace(root="x"))
    assert tau_calibration.service(adapter)["calibration"] == "disabled_by_policy"
    ledger = configured()
    reworded = blinding.policy({"proton": ENABLED}, "canonical_af2_binder_aligned")
    reworded["calibration_panel"]["role"] = "reworded prose"
    ledger._mutate("reword", {}, lambda s: s["ph_tau_blinding"].__setitem__("policy", reworded))
    blinding.configure(ledger, {"proton": ENABLED}, "canonical_af2_binder_aligned")  # semantic fields equal: resumes


def test_pre_policy_observation_of_a_lambda_positive_arm_is_an_exposure():
    """An observation of a lambda>0 arm made before the policy was recorded is an exposure."""
    state = block_state()
    state["advisory_observations"] = {"r": {"kind": "complex_prediction", "status": "complete", "input_ref": ref("native7")}}
    ledger = configured(state=state)
    found = blinding.exposures(ledger.read())
    assert found and found[0]["observation_id"] == "r"


def bind(ledger, sha="d" * 64, *, retrospective=False):
    manifest = {"manifest_id": digest(sha), "calibration_receipt_id": digest("r"), "calibration_receipt_sha256": "s",
                "tau": {"pLDDT": 1.}, "reviewer": "u"}
    events = ledger.events()
    return ledger._mutate("ph_tau_freeze", {"manifest_sha256": sha},
                          lambda s: blinding.bind_freeze(s, manifest=manifest, manifest_sha256=sha,
                                                         allow_retrospective=retrospective, events=events))


def test_freeze_binding_unblinds_once_and_is_prospective_only_without_exposure():
    ledger = configured()
    ledger._mutate("complete", {}, complete_all)
    assert blinding.record_blinded(ledger)["blinded_complete_total"] == 6
    assert blinding.record_blinded(ledger) is None  # idempotent
    freeze = bind(ledger)
    state = ledger.read()
    assert freeze["temporal_status"] == "prospective" and freeze["blinded_lambda_positive_L_complete"] == 6
    assert state["ph_tau_blinding"]["unblinded"] == {"basis": "tau_freeze_manifest", "manifest_sha256": "d" * 64,
                                                      "at_revision": freeze["bound_at_revision"]}
    assert not blinding.view(state)["active"]
    derived = blinding.freeze_binding(state, "d" * 64)
    assert derived["temporal_status"] == "prospective" and derived["unblind_bound_to_manifest"]
    with pytest.raises(LookupError):
        blinding.freeze_binding(state, "e" * 64)
    with pytest.raises(blinding.TauFreezeRefused, match="already frozen"):
        bind(ledger, "e" * 64)


def test_forfeit_and_unblinded_policy_make_freeze_refused_or_retrospective():
    ledger = configured()
    blinding.forfeit(ledger, reason="deadline reached, export without tau", operator="op")
    with pytest.raises(blinding.TauFreezeRefused, match="no longer possible"):
        bind(ledger)
    freeze = bind(ledger, retrospective=True)
    assert freeze["temporal_status"] == "retrospective"
    assert blinding.freeze_binding(ledger.read(), "d" * 64)["temporal_status"] == "retrospective"
    target_frame = configured("canonical_af2_target_aligned", {})
    target_frame._mutate("complete", {}, complete_all)
    assert blinding.status_of(target_frame.read()) == "disabled_by_policy"
    assert len(blinding.exposures(target_frame.read())) == 6
    with pytest.raises(ValueError, match="written reason"):
        blinding.forfeit(configured(), reason="x", operator="op")
    with pytest.raises(blinding.TauFreezeRefused, match="not active"):
        blinding.forfeit(target_frame, reason="deadline reached, export without tau", operator="op")


def test_temporal_status_is_derived_from_ledger_events_not_from_the_freeze_record():
    """Verified pre-freeze events outweigh a forged temporal-status label."""
    ledger = configured()
    revision = ledger.read()["revision"] + 1
    ledger._events.insert(0, {"revision": revision - 1, "event": "ph_tau_unblind_forfeit", "payload": {}})
    bind(ledger, retrospective=True)
    tampered = ledger.read()
    assert tampered["ph_tau_blinding"]["freeze"]["event_exposures_at_freeze"]
    tampered["ph_tau_blinding"]["freeze"]["temporal_status"] = "prospective"
    derived = blinding.freeze_binding(tampered, "d" * 64)
    assert derived["temporal_status"] == "retrospective" and derived["event_exposures"]
    plain = configured("canonical_af2_target_aligned", {})
    revision = plain.read()["revision"] + 1
    plain._events.append({"revision": revision - 1, "event": "finish_evaluation",
                          "payload": {"obligation_id": "o3", "receipt_ref": ref("L_o3")}})
    bind(plain, retrospective=True)
    assert blinding.freeze_binding(plain.read(), "d" * 64)["temporal_status"] == "retrospective"
    other = configured()
    bind(other)
    state = other.read()
    state["ph_tau_blinding"]["unblinded"]["manifest_sha256"] = "f" * 64
    assert blinding.freeze_binding(state, "d" * 64)["temporal_status"] == "retrospective"


def test_tau_status_requires_the_ledger_binding_and_uses_the_ledger_temporal_status(tmp_path):
    from trex.proton import calibration as cal
    from trex.tests.fixtures import proton_calibration as tc
    tc.freeze(tmp_path)
    good = tc.status(tmp_path)
    assert good["status"] == "frozen" and good["temporal_status"] == "prospective"
    assert good["temporal_derivation"]["derived_from"].startswith("campaign ledger")
    ledger_path = tmp_path / "sequence_tranches.json"
    original = json.loads(ledger_path.read_text())
    # 1. The manifest file alone (ledger record removed): unbound.
    unbound = copy.deepcopy(original)
    unbound["ph_tau_blinding"]["freeze"] = None
    assert tc.status(tmp_path, ledger_state=unbound)["failure"] == "unbound_or_legacy"
    # 2. No ledger file at all: unbound, never trusted.
    ledger_path.unlink()
    missing = tc.status(tmp_path)
    assert missing["failure"] == "unbound_or_legacy" and not missing["expansion_enabled"]
    # 3. Ledger freeze record disagreeing with the manifest tau: integrity.
    changed = copy.deepcopy(original)
    changed["ph_tau_blinding"]["freeze"]["tau"] = {"pLDDT": 9., "ipTM": .5, "scRMSD": 2.}
    assert tc.status(tmp_path, ledger_state=changed)["failure"] == "integrity"
    # 4. The manifest claims prospective but the ledger shows an earlier exposure: retrospective.
    exposed = copy.deepcopy(original)
    revision = exposed["ph_tau_blinding"]["freeze"]["bound_at_revision"]
    exposed["ph_tau_blinding"]["freeze"]["event_exposures_at_freeze"].insert(0,
        {"reason": "event:ph_tau_unblind_forfeit", "revision": revision - 1})
    derived = tc.status(tmp_path, ledger_state=exposed)
    assert derived["temporal_status"] == "retrospective" and not derived["expansion_enabled"]
    assert "manifest_temporal_status_differs_from_ledger_derivation" in derived["reasons"]
    assert json.loads((cal.tau_root(tmp_path) / "freeze_manifest.json").read_text())["temporal_status"] == "prospective"


def test_unbound_manifest_left_by_a_crash_is_rebound_only_with_identical_content(tmp_path):
    from trex.proton import calibration as cal
    from trex.tests.fixtures import proton_calibration as tc
    ledger_path = tmp_path / "sequence_tranches.json"
    manifest = tc.freeze(tmp_path)
    before, _ = tc.ledger_with(tmp_path, False)
    ledger_path.write_text(json.dumps(before))  # ledger commit lost after the manifest write
    assert tc.status(tmp_path)["failure"] == "unbound_or_legacy"
    again = tc.freeze(tmp_path)
    assert again["calibration_receipt_id"] == manifest["calibration_receipt_id"]
    assert tc.status(tmp_path)["status"] == "frozen"
    ledger_path.write_text(json.dumps(before))
    with pytest.raises(blinding.TauFreezeRefused, match="unbound freeze manifest with other content"):
        tc.freeze(tmp_path, tau={"pLDDT": 4., "ipTM": .05, "scRMSD": .5})
    assert cal.tau_root(tmp_path).joinpath("freeze_manifest.json").exists()


def test_withholding_meaning_is_shown_only_while_values_are_withheld():
    """task_context.ph_tau says lambda>0 L values are withheld only while they are: not when the
    policy disables blinding (the release goals definition) or the ledger has no policy."""
    blinded = configured()
    blinded._mutate("complete", {}, complete_all)
    active = blinding.context_view(blinded.read())
    assert active["blinding_status"] == "blinded_pending_tau_freeze"
    assert active["lambda_positive_results"]["values_withheld"] and active["meaning"] == blinding.MEANING
    disabled = configured(proton={"prospective_tau_blinding": False, "tau_calibration": {"enabled": False}})
    disabled._mutate("complete", {}, complete_all)
    shown = blinding.context_view(disabled.read())
    assert shown["blinding_status"] == "disabled_by_policy"
    assert shown["lambda_positive_results"]["values_withheld"] is False and "meaning" not in shown
    unconfigured = blinding.context_view(block_state())
    assert unconfigured["blinding_status"] == "not_configured" and "meaning" not in unconfigured
