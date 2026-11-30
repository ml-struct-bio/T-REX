"""Load operator-installed method definitions without importing model libraries."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Callable

# Fixed provider aliases for plugins in this checkout's plugins/ tree. New packages
# register through trex.backends.
LEGACY_PROVIDERS = {
    "esmfold2_full": "trex_esmfold2.adapter:full_definition",
    "esmfold2_fast": "trex_esmfold2.adapter:fast_definition",
    "esmfold2_design": "trex_esmfold2.adapter:design_definition",
    "guideflip": "trex_guideflip.adapter:definition",
    "protenix_v2": "trex_protenix.adapter:definition",
}


def import_plugin(module):
    """Use this checkout's plugin when present, otherwise an installed package."""
    package = module.split(".")[0]
    if not re.fullmatch(r"trex_[a-z][a-z0-9_]*", package):
        raise ValueError("Method providers must use a trex_<name> package")
    root = Path(__file__).resolve().parents[2] / "plugins"
    source = root / ("trex-" + package[5:].replace("_", "-")) / "src" / package
    if source.is_dir():
        loaded = sys.modules.get(package)
        if loaded is not None and Path(loaded.__file__).resolve() != source / "__init__.py":
            raise ValueError("Plugin import belongs to a different checkout: " + package)
        if loaded is None:
            spec = importlib.util.spec_from_file_location(
                package, source / "__init__.py", submodule_search_locations=[str(source)])
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[package] = loaded
            try:
                spec.loader.exec_module(loaded)
            except BaseException:
                sys.modules.pop(package, None)
                raise
    return importlib.import_module(module)


def _nothing(*args, **kwargs):
    return None


def _empty(*args, **kwargs):
    return {}


@dataclass(frozen=True)
class NativeMethod:
    """A completion-marker worker with plugin-owned native I/O and metadata."""
    provider: str
    manifest: Path
    run: Callable
    validate_assets: Callable
    protocol: Callable
    resources: Callable = _empty
    prepare: Callable = _empty
    launch_environment: Callable = _empty
    collect: Callable = _nothing
    validate_environment: Callable = _nothing
    validate_dependencies: Callable = _nothing

    @property
    def spec(self):
        from ..backend_manifest import load_manifest
        data, _, _, _ = load_manifest(self.manifest)
        if data["schema"] != "trex.native-method.v1":
            raise ValueError("Unsupported native method definition")
        if data["role"] not in {"generator", "refilter"}:
            raise ValueError("Use a custom adapter for sequence redesign")
        # This convenience worker has one count knob and single-chain identity.
        # Extra scientific choices must be bounded enums; arbitrary numeric
        # protocols use adapter_from_manifest/BackendAdapter.
        work = set(data["work_budget"]["parameters"])
        extra = set(data["parameters"]) - work
        if (len(data["work_budget"]["parameters"]) != 1
                or not work <= set(data["parameters"])
                or any(data["parameters"][key]["type"] != "enum"
                       or data["parameters"][key].get("default") not in data["parameters"][key]["values"]
                       for key in extra)
                or not 1 <= data["target_support"]["min_chains"] <= data["target_support"]["max_chains"] <= 25
                or data["target_support"]["forbidden_surfaces"]):
            raise ValueError("Use a custom adapter for additional knobs or multichain conditioning")
        return data

    @property
    def family(self):
        return self.spec["family"]

    @property
    def refilter(self):
        return self.spec["role"] == "refilter"

    def source_hash(self):
        # Every Python/JSON resource in this installed package participates.
        root = self.manifest.parent
        files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob("*"))
                 if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts}
        return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()

    @property
    def source_root(self):
        return self.manifest.parent.parent


def load_definition(provider, family=None):
    module, sep, attribute = provider.partition(":")
    if not sep or not attribute.isidentifier():
        raise ValueError("Invalid operator method provider")
    value = getattr(import_plugin(module), attribute)()
    if not isinstance(value, NativeMethod) or value.provider != provider:
        raise ValueError("Method provider returned a mismatched definition")
    if family is not None and value.family != family:
        raise ValueError("Method provider returned a different family")
    return value


def definition_for(family):
    provider = LEGACY_PROVIDERS.get(family)
    if provider:
        return load_definition(provider, family)
    from ..backend_extensions import get_backend_adapter
    adapter = get_backend_adapter(family)
    definition = getattr(adapter, "native_definition", None)
    if not isinstance(definition, NativeMethod):
        raise ValueError("No registered native method definition: " + family)
    return definition
