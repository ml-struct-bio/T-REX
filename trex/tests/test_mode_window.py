"""The selector's default mode window resolves the explore floor."""

from __future__ import annotations

from trex.selector import SelectorConfig


def test_default_k_is_resolvable():
    """The default K must be large enough to resolve the explore floor."""
    assert SelectorConfig().mode_window_k >= 10
