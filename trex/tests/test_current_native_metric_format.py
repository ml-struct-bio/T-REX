"""Current native metric carriers stay explicit without altering scientific values."""
from types import SimpleNamespace

import pytest

from trex.output_parsers import native_metrics as nm


@pytest.mark.parametrize("family", sorted(nm.COMPLEXA_FAMILIES))
def test_current_semantic_axes_roundtrip_without_value_conversion(family):
    keys = nm.diagnostic_write_keys(family)
    values = {axis: index / 10 - 0.5 for index, axis in enumerate(keys)}
    metrics = nm.native_diagnostics(family, values)
    assert metrics == {key: values[axis] for axis, key in keys.items()}
    record = SimpleNamespace(method_family=family, metrics=metrics)
    assert {axis: nm.native_diagnostic_value(record, axis) for axis in keys} == values
    assert nm.native_diagnostics(family, {axis: None for axis in keys}) == {}


@pytest.mark.parametrize("family,axis,obsolete_keys", [
    ("complexa_beam", "ipTM", ["ipTM"]),
    ("complexa_best_of_n", "min_ipae", ["min_ipae"]),
    ("complexa_mcts", "contact_loss", ["contact_loss", "contact_density", "complexa_native_contact_density"]),
    ("complexa_fk_steering", "interface_contact_loss", ["interface_contact_loss", "interface_contact_density", "complexa_native_interface_contact_density"]),
])
def test_retired_carriers_are_not_retried_for_semantic_axes(family, axis, obsolete_keys):
    for key in obsolete_keys:
        record = SimpleNamespace(method_family=family, metrics={key: 0.4})
        assert nm.native_diagnostic_value(record, axis) is None
    current = nm.native_diagnostic_key(family, axis)
    record = SimpleNamespace(method_family=family, metrics={current: 0.4, **dict.fromkeys(obsolete_keys, 9.0)})
    assert nm.native_diagnostic_value(record, axis) == 0.4
    record.metrics[current] = None
    assert nm.native_diagnostic_value(record, axis) is None


@pytest.mark.parametrize("family,key", [
    ("bindcraft2", "bindcraft2_native_iptm"),
    ("pxdesign", "pxdesign_iptm"),
    ("rfd4_proteina", "rfd4_proteina_iptm"),
    ("protenix", "protenix_iptm"),
    ("esmfold2_design", "esmfold2_design_ptm"),
])
def test_current_plugin_prefixed_axes_remain_accessible(family, key):
    record = SimpleNamespace(method_family=family, metrics={key: 0.87, "iptm": 0.99})
    assert nm.is_native_metric_key(family, key)
    assert nm.native_diagnostic_value(record, key) == 0.87
    assert nm.native_diagnostic_value(record, "iptm") is None


@pytest.mark.parametrize("axis,other", [("iptm", "ipTM"), ("ipTM", "iptm")])
def test_canonical_and_explicit_legacy_af2_refold_read_only_the_exact_axis(axis, other):
    record = SimpleNamespace(method_family="structure_refilter", metrics={axis: 0.81})
    assert nm.native_diagnostic_value(record, axis) == 0.81
    assert nm.native_diagnostic_value(record, other) is None
    record.metrics[other] = 0.72
    assert nm.native_diagnostic_value(record, axis) == 0.81
    assert nm.native_diagnostic_value(record, other) == 0.72


@pytest.mark.parametrize("family", ["complexa_beam", "complexa_mcts", "pxdesign", "proteinmpnn_redesign", ""])
def test_arbitrary_unprefixed_axes_are_not_inferred(family):
    record = SimpleNamespace(method_family=family, metrics={"new_axis": 0.7})
    assert nm.native_diagnostic_value(record, "new_axis") is None


def test_missing_namespace_axis_is_rejected_and_missing_measurement_stays_missing():
    with pytest.raises(ValueError, match="No native namespace"):
        nm.native_diagnostics("complexa_beam", {"contact_density": 0.4})
    record = SimpleNamespace(method_family="complexa_beam", metrics={})
    assert nm.native_diagnostic_value(record, "contact_loss") is None
    assert not hasattr(nm, "native_namespace_enabled")
    assert not hasattr(nm, "LEGACY_COMPLEXA_DIAGNOSTIC_KEYS")
    assert not hasattr(nm, "LEGACY_BINDCRAFT_DIAGNOSTIC_KEYS")
