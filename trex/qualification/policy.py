"""Certification is optional; execution inputs and frozen-run integrity are not."""
from __future__ import annotations

import json
import os
from pathlib import Path


def required(config=None):
    """A frozen config requires qualification unless it sets ``require_qualification: false``;
    direct developer launches (no frozen config) need no proof."""
    if config is None:
        path = os.environ.get("TREX_TRANCHE_CONFIG")
        if not path:
            return False
        config = json.loads(Path(path).read_text())
    value = config.get("require_qualification", True)
    if type(value) is not bool:
        raise ValueError("require_qualification must be boolean")
    return value


def execution_contract(value):
    """Copy execution settings, never a recorded qualification verdict.

    Accepts an explicit contract or the execution fields of an existing receipt.
    No parameter limits, output counts or controls are guessed from search hints.
    """
    from copy import deepcopy
    fields = ("native_parameters", "output_bound_semantics", "control_support")
    missing = [key for key in fields if not isinstance(value.get(key), dict)]
    if missing:
        raise ValueError(f"Execution contract lacks {missing}; declare these settings explicitly")
    return deepcopy({key: value[key] for key in (*fields, "length_domain") if key in value})
