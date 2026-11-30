"""Import alias for the optional Protenix plugin."""
from .catalog import import_plugin
_native = import_plugin("trex_protenix.native")
# Expose the plugin's import/monkeypatch surface here without duplicating its implementation.
def __getattr__(name):
    return getattr(_native, name)
