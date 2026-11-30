"""What each qualification receipt binds: closure roots and data per method/protocol.

A method receipt certifies native behaviour: how the launch is constructed
(trex.native.launch and the family backend), what runs in the worker process, and
how its outputs are parsed. Scheduling, prompts, reports and the LLM loop are not
part of that behaviour and are not bound. Observation receipts bind the observation
modules; their closures, like method closures, hold no controller, LLM or reporting
code.
"""
from __future__ import annotations

from pathlib import Path

NATIVE_LAUNCH = "trex.native.launch"

#: Built-in families: launch construction, worker entry point (if a trex module)
#: and output parser.
BUILTIN_METHOD_ROOTS = {
    "structure_refilter": (NATIVE_LAUNCH, "trex.af2_refilter_runner", "trex.output_parsers.af2_refilter"),
    "proteinmpnn_redesign": (NATIVE_LAUNCH, "trex.output_parsers.proteinmpnn"),
    "complexa_beam": (NATIVE_LAUNCH, "trex.output_parsers.complexa"),
    "complexa_best_of_n": (NATIVE_LAUNCH, "trex.output_parsers.complexa"),
    "complexa_fk_steering": (NATIVE_LAUNCH, "trex.output_parsers.complexa"),
    "complexa_mcts": (NATIVE_LAUNCH, "trex.output_parsers.complexa"),
    "arcrefine": (NATIVE_LAUNCH, "trex.arcrefine_adapter", "trex.arcrefine_input", "trex.arcrefine_output"),
    "proton_pottsmpnn_redesign": (NATIVE_LAUNCH, "trex.proton.adapter", "trex.proton.runner"),
}

#: Plugin families run through the generic adapter and worker plus their package.
PLUGIN_RUNTIME_ROOTS = (NATIVE_LAUNCH, "trex.methods.adapters", "trex.methods.worker")

PLUGIN_DATA_SUFFIXES = ("json", "yaml", "yml", "toml")

#: Observation protocols: request construction, worker and ingestion modules.
_OBSERVATION_COMMON = ("trex.observations.protocols", "trex.observations.identity", "trex.observations.ledger",
                       "trex.observations.requests", "trex.observations.ingest", "trex.observations.structure",
                       "trex.observations.backends")
OBSERVATION_ROOTS = {
    "boltz2_complex_prediction": _OBSERVATION_COMMON + ("trex.observations.boltz2", "trex.observations.boltz2_worker",
                                                     "trex.observations.r_pose"),
    "mouse_af2_refold": _OBSERVATION_COMMON + ("trex.observations.mouse", "trex.af2_refilter_runner",
                                              "trex.af2_observation", "trex.af2_protocol", "trex.af2_chain_identity",
                                              "trex.campaign_profiles", "trex.backends.af2"),
    "esmfold2_complex_prediction": _OBSERVATION_COMMON + ("trex.observations.r_pose",),
    "proton_energy_decomposition": _OBSERVATION_COMMON + ("trex.observations.linkage", "trex.proton.scores",
                                                          "trex.proton.adapter", "trex.proton.runner"),
    "protenix_complex_prediction": _OBSERVATION_COMMON + ("trex.observations.protenix",
                                                       "trex.observations.protenix_worker", "trex.observations.r_pose"),
}

#: Plugin packages whose code an observation protocol runs.
OBSERVATION_PLUGINS = {
    "esmfold2_complex_prediction": ("trex-esmfold2-r", "trex-esmfold2"),
}


def _plugin_modules(repo_root: Path, package: str) -> tuple[list[str], list[str]]:
    root = repo_root / "plugins" / package
    if not root.is_dir():
        raise ValueError(f"Unknown plugin package: {package}")
    modules, data = [], []
    for source in sorted((root / "src").glob("*")):
        if not (source / "__init__.py").is_file():
            continue
        for path in sorted(source.rglob("*.py")):
            relative = path.relative_to(root / "src").with_suffix("")
            parts = list(relative.parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            modules.append(".".join(parts))
        for suffix in PLUGIN_DATA_SUFFIXES:
            data.extend(str(p.relative_to(repo_root)) for p in sorted(source.rglob(f"*.{suffix}")))
    if (root / "pyproject.toml").is_file():
        data.append(str((root / "pyproject.toml").relative_to(repo_root)))
    return modules, data


def method_scope(repo_root: Path, family: str, *, plugin_packages=()) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(roots, data) bound by a method qualification receipt for ``family``."""
    repo_root = Path(repo_root)
    if plugin_packages:
        roots, data = list(PLUGIN_RUNTIME_ROOTS), []
        for package in plugin_packages:
            modules, files = _plugin_modules(repo_root, package)
            roots.extend(modules)
            data.extend(files)
    elif family in BUILTIN_METHOD_ROOTS:
        roots, data = list(BUILTIN_METHOD_ROOTS[family]), []
    else:
        raise ValueError(f"No qualification scope is declared for method family {family}")
    spec = Path("trex/data/config/methods") / f"{family}.json"
    if (repo_root / spec).is_file():
        data.append(str(spec))
    return tuple(sorted(set(roots))), tuple(sorted(set(data)))


def observation_scope(repo_root: Path, protocol_id: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(roots, data) bound by an observation qualification receipt for ``protocol_id``."""
    repo_root = Path(repo_root)
    if protocol_id not in OBSERVATION_ROOTS:
        raise ValueError(f"No qualification scope is declared for observation protocol {protocol_id}")
    roots, data = list(OBSERVATION_ROOTS[protocol_id]), ["trex/data/config/trex/observation_protocols_v2.json"]
    for package in OBSERVATION_PLUGINS.get(protocol_id, ()):
        modules, files = _plugin_modules(repo_root, package)
        roots.extend(modules)
        data.extend(files)
    return tuple(sorted(set(roots))), tuple(sorted(set(data)))
