"""Metadata and validation for the ESMFold2 full multichain R method; no model import here.

Assets/environment are exactly those of ``esmfold2_full`` (pinned ESMFold2 full
checkpoint, ESM-C 6B backbone, CCD dictionary). The ``trex_esmfold2`` package
is reused without modification, so its esmfold2_design/full/fast qualifications
keep their plugin source hash. This package is a separate qualification unit.
"""
from pathlib import Path

from trex.methods.catalog import NativeMethod, import_plugin

FAMILY = "esmfold2_r_multichain"
PROVIDER = __name__ + ":definition"


def _esm():
    return import_plugin("trex_esmfold2.adapter")


def validate_assets(runtime):
    if runtime.get("design_source_overlay") is not None:
        raise ValueError("The R observation never uses a design-cookbook overlay")
    _esm().validate_assets(runtime, family="esmfold2_full")


def validate_planned_assets(runtime, models):
    """Every checkpoint of the frozen sample plan is a pinned, hash-bound runtime model.

    ``validate_assets`` checks the full checkpoint the method always needs; a planned Fast
    checkpoint must be in the verified runtime manifest as well, never an unbound cache load.
    """
    from .native import CHECKPOINTS
    models = list(models)
    if not models or len(set(models)) != len(models) or any(m not in CHECKPOINTS for m in models):
        raise ValueError("Unknown or repeated ESMFold2 checkpoint in the frozen sample plan")
    if runtime.get("design_source_overlay") is not None:
        raise ValueError("The R observation never uses a design-cookbook overlay")
    for model in models:
        _esm().validate_assets(runtime, family=model)


def protocol(runtime):
    constants = import_plugin("trex_esmfold2.constants")
    from .native import CHECKPOINTS
    return {"model": "biohub/ESMFold2", "checkpoint": "full", "fold_settings": dict(constants.FOLD_PROTOCOL),
            "checkpoints": dict(CHECKPOINTS),
            "checkpoint_selection": "protocol.observation.sample_models (frozen per observation; default esmfold2_full)",
            "target_conditioning": "sequence", "msa_mode": "query_only", "templates": "none", "initial_guess": "none",
            "multichain_input": "one_ProteinInput_per_physical_chain", "full_critic_ensemble": False,
            "guideflip_validation_protocol": None}


def launch_environment(root, runtime):
    return _esm().launch_environment(root, runtime)


def validate_environment(runtime):
    return _esm().validate_environment(runtime)


def run(root, launch):
    from .native import run_r
    run_r(root, launch)


def definition():
    return NativeMethod(provider=PROVIDER, manifest=Path(__file__).with_name(FAMILY + ".json"), run=run,
                        validate_assets=validate_assets, protocol=protocol, launch_environment=launch_environment,
                        validate_environment=validate_environment)
