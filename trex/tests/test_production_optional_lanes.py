"""Production activation: optional lanes (pH redesign, advisory observations) never block the core.

Fixture receipts only; nothing here qualifies a real campaign. Lanes come from the single
method resolver (MethodSpec.lane), the fixture family is an allowlisted built-in
(``FAMILY``) and a configured lane is also launched
(``launch.enabled_families`` = configured methods + evaluator closure).
"""
import pytest

from trex.execution import production
from trex.execution.campaign_runtime import OPTIONAL_LANE_FAMILIES, PROTON_FAMILY
from trex.methods import spec as method_spec
from trex.tests.fixtures.production_activation import ENABLED, FAMILY, activation  # noqa: F401 - pytest fixture


def add_proton(config, write, body, receipt=None):
    ref = write("proton_method.json", body) if body is not None else None
    config["campaign"]["capabilities"][PROTON_FAMILY] = (
        {"qualification_receipt": ref["path"], "qualification_sha256": ref["sha256"]} if ref else {})
    if receipt is not None:  # the configured lane is launched too (enabled-family rule)
        receipt["launch"]["enabled_families"] = list(ENABLED) + [PROTON_FAMILY]


QUALIFIED = {"status": "qualified", "method_family": PROTON_FAMILY,
             "native_sources": {"trex/fixture.py": "fixture"}, "runtime_files": {"fixture": "fixture"}}


def test_optional_lane_names_are_importable():
    assert PROTON_FAMILY in OPTIONAL_LANE_FAMILIES
    # One definition: the runtime name is the lane policy of the method specs.
    assert OPTIONAL_LANE_FAMILIES is method_spec.OPTIONAL_LANE_FAMILIES
    assert method_spec.method_lane(PROTON_FAMILY) == "optional" and method_spec.method_lane(FAMILY) == "core"


def test_drifted_or_missing_optional_lane_is_unavailable_not_fatal(activation):
    config, receipt, source, write, freeze = activation
    add_proton(config, write, QUALIFIED, receipt)
    freeze()
    report = production.activation_report(config, source_root=source)
    assert report["activation"] == receipt and report["optional_lanes"][PROTON_FAMILY]["status"] == "receipt_verified"
    assert report["core_methods"] == [FAMILY]
    # Drift after review: the receipt file changes, only the lane becomes unavailable.
    path = config["campaign"]["capabilities"][PROTON_FAMILY]["qualification_receipt"]
    open(path, "w").write("{}")
    report = production.activation_report(config, source_root=source)
    lane = report["optional_lanes"][PROTON_FAMILY]
    assert lane["status"] == "unavailable" and "changed" in lane["reason"]
    assert production.validate_activation(config, source_root=source) == receipt
    add_proton(config, write, None)  # configured lane without any receipt
    freeze()
    lane = production.activation_report(config, source_root=source)["optional_lanes"][PROTON_FAMILY]
    assert lane["status"] == "unavailable" and "KeyError" in lane["reason"]
    add_proton(config, write, {**QUALIFIED, "status": "qualification_only"})
    freeze()
    lane = production.activation_report(config, source_root=source)["optional_lanes"][PROTON_FAMILY]
    assert lane["status"] == "unavailable" and "qualified source-pinned" in lane["reason"]


def test_core_drift_still_fails_activation(activation):
    config, receipt, source, write, freeze = activation
    add_proton(config, write, QUALIFIED, receipt)
    freeze()
    open(config["campaign"]["capabilities"][FAMILY]["qualification_receipt"], "w").write("{}")
    with pytest.raises(ValueError, match="changed"):
        production.validate_activation(config, source_root=source)


def test_optional_lane_alone_cannot_activate(activation):
    config, receipt, source, write, freeze = activation
    add_proton(config, write, QUALIFIED)
    config["campaign"]["capabilities"].pop(FAMILY)
    freeze()
    with pytest.raises(ValueError, match="core method"):
        production.validate_activation(config, source_root=source)


def test_launch_enabling_only_optional_lanes_cannot_activate(activation):
    config, receipt, source, write, freeze = activation
    add_proton(config, write, QUALIFIED)
    receipt["launch"]["enabled_families"] = [PROTON_FAMILY]
    freeze()
    with pytest.raises(ValueError, match="only optional lanes"):
        production.validate_activation(config, source_root=source)


def test_registered_observation_protocols_are_optional_lanes(activation, monkeypatch):
    config, receipt, source, write, freeze = activation
    # mouse_af2_refold declares the structural campaign scope; its execution adapter is
    # registered the way a prepared structural run registers it.
    import os
    from trex.observations.protocols import EXECUTION_ADAPTERS
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", ",".join(filter(None, [
        os.environ.get("TREX_BACKEND_PLUGINS"), EXECUTION_ADAPTERS["observation_af2"]])))
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    config["campaign"]["observation_protocols"]["mouse_af2_refold"] = {"kind": 'mouse_refold'}
    freeze()
    report = production.activation_report(config, source_root=source)
    assert report["activation"] == receipt
    assert report["observation_protocols"]["mouse_af2_refold"]["status"] == "unavailable"
    ref = write("mouse_q.json", {"status": "qualified", "protocol_id": "mouse_af2_refold"})
    config["campaign"]["observation_protocols"]["mouse_af2_refold"] = {
        "kind": 'mouse_refold', "qualification_receipt": ref["path"], "qualification_sha256": ref["sha256"]}
    freeze()
    status = production.activation_report(config, source_root=source)["observation_protocols"]["mouse_af2_refold"]
    assert status["status"] == "receipt_verified_runtime_check_pending" and status["lane"] == "optional"
    # A structural-scoped protocol in a target-frame campaign is recorded unavailable, never fatal.
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    status = production.activation_report(config, source_root=source)["observation_protocols"]["mouse_af2_refold"]
    assert status["status"] == "unavailable" and "campaign_observation_profile_is_not_canonical_af2_binder_aligned" in status["reason"]
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    config["campaign"]["observation_protocols"]["mouse_unregistered"] = {"kind": 'mouse_refold'}
    freeze()
    with pytest.raises(ValueError, match="observation adapter"):
        production.validate_activation(config, source_root=source)
