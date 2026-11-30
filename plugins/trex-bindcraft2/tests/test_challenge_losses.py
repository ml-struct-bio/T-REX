import pytest
from trex_bindcraft2.adapter import _integers, create_adapter


def test_native_loss_weights_are_numbers_not_integer_knobs(monkeypatch):
    monkeypatch.setenv("TREX_OFFICIAL_BINDER_DEFAULTS", "0")
    assert _integers({"weights_interface_pae": .15}) == {"weights_interface_pae": .15}
    assert "weights_interface_pae" not in create_adapter().capability.integer_params
    for delta in ({"weights_interface_pae": float("nan")}, {"weights_interface_pae": 2},
                  {"weights_interface_pae": True}, {"pH_loss": .1}):
        with pytest.raises(ValueError): _integers(delta)


def test_official_defaults_still_lock_losses(monkeypatch):
    monkeypatch.setenv("TREX_OFFICIAL_BINDER_DEFAULTS", "1")
    assert "weights_interface_pae" not in create_adapter().capability.allowed_params
    with pytest.raises(ValueError, match="official_binder_defaults"):
        _integers({"weights_interface_pae": .15})
