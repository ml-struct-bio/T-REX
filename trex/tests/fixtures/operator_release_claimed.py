"""Fixtures and helpers that ``test_operator_release_claimed.py`` shares with other test modules."""

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def load_operator():
    spec = importlib.util.spec_from_file_location('tranche_operator', ROOT / 'scripts' / 'tranche_operator.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
