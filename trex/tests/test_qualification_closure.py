"""trex.closure.v1: receipts bind exactly the import closure of their roots."""
import pytest

from trex.qualification import closure


def _write(root, relative, text=""):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def repo(tmp_path):
    _write(tmp_path, "trex/__init__.py")
    _write(tmp_path, "trex/native/__init__.py")
    _write(tmp_path, "trex/native/launch.py",
           "from __future__ import annotations\n"
           "import json\n"
           "from typing import TYPE_CHECKING\n"
           "from . import helpers\n"
           "from .helpers import make_argv\n"
           "if TYPE_CHECKING:\n"
           "    from trex.controller import Slot\n"
           "else:\n"
           "    from trex.native import runtime\n"
           "def build():\n"
           "    from ..parsers.simple import parse\n"
           "    return make_argv(), parse\n")
    _write(tmp_path, "trex/native/helpers.py", "def make_argv():\n    return ['x']\n")
    _write(tmp_path, "trex/native/runtime.py", "SEED = 0\n")
    _write(tmp_path, "trex/parsers/__init__.py")
    _write(tmp_path, "trex/parsers/simple.py", "import numpy\n\ndef parse():\n    return 1\n")
    _write(tmp_path, "trex/controller.py", "from trex.native import launch\nclass Slot: pass\n")
    _write(tmp_path, "trex/reporting.py", "VALUE = 1\n")
    _write(tmp_path, "trex/data/methods/x.json", "{}\n")
    _write(tmp_path, "plugins/trex-demo/src/trex_demo/__init__.py")
    _write(tmp_path, "plugins/trex-demo/src/trex_demo/adapter.py", "from trex.native.helpers import make_argv\n")
    return tmp_path


def test_closure_follows_lazy_relative_and_parent_imports_but_not_type_checking(repo):
    bound = closure.compute(repo, ["trex.native.launch"], data=["trex/data/methods/x.json"])
    assert set(bound.files) == {
        "trex/__init__.py", "trex/native/__init__.py", "trex/native/launch.py", "trex/native/helpers.py",
        "trex/native/runtime.py", "trex/parsers/__init__.py", "trex/parsers/simple.py",
        "trex/data/methods/x.json"}
    assert "trex/controller.py" not in bound.files          # TYPE_CHECKING-only import
    assert bound.algorithm == closure.ALGORITHM
    assert bound.unresolved == ()


def test_edits_outside_the_closure_keep_it_valid(repo):
    record = closure.compute(repo, ["trex.native.launch"]).as_record()
    (repo / "trex/controller.py").write_text("# scheduling change\n")
    (repo / "trex/reporting.py").write_text("VALUE = 2\n")
    assert closure.verify(repo, record).files == record["files"]


def test_edit_inside_or_new_dependency_invalidates(repo):
    record = closure.compute(repo, ["trex.native.launch"]).as_record()
    (repo / "trex/native/helpers.py").write_text("def make_argv():\n    return ['y']\n")
    with pytest.raises(closure.ClosureError, match="changed="):
        closure.verify(repo, record)
    (repo / "trex/native/helpers.py").write_text("def make_argv():\n    return ['x']\n")
    closure.verify(repo, record)
    (repo / "trex/native/helpers.py").write_text(
        "def make_argv():\n    from trex import reporting\n    return ['x']\n")
    with pytest.raises(closure.ClosureError, match="added=\\['trex/reporting.py'\\]"):
        closure.verify(repo, record)


def test_declared_data_is_bound_and_must_exist(repo):
    record = closure.compute(repo, ["trex.native.helpers"], data=["trex/data/methods/*.json"]).as_record()
    assert "trex/data/methods/x.json" in record["files"]
    (repo / "trex/data/methods/x.json").write_text('{"changed": true}\n')
    with pytest.raises(closure.ClosureError):
        closure.verify(repo, record)
    with pytest.raises(closure.ClosureError, match="not found"):
        closure.compute(repo, ["trex.native.helpers"], data=["trex/data/missing.json"])
    with pytest.raises(closure.ClosureError, match="repository-relative"):
        closure.compute(repo, ["trex.native.helpers"], data=["../outside.json"])


def test_plugin_packages_are_first_party(repo):
    bound = closure.compute(repo, ["trex_demo.adapter"])
    assert set(bound.files) == {"plugins/trex-demo/src/trex_demo/__init__.py",
                                "plugins/trex-demo/src/trex_demo/adapter.py",
                                "trex/__init__.py", "trex/native/__init__.py", "trex/native/helpers.py"}


def test_unknown_roots_and_dynamic_imports_are_explicit(repo):
    with pytest.raises(closure.ClosureError, match="Unknown root"):
        closure.compute(repo, ["trex.nowhere"])
    (repo / "trex/native/helpers.py").write_text(
        "import importlib\n"
        "def load(name):\n    return importlib.import_module(name)\n"
        "def fixed():\n    return importlib.import_module('trex.native.runtime')\n")
    bound = closure.compute(repo, ["trex.native.helpers"])
    assert "trex/native/runtime.py" in bound.files
    assert bound.unresolved == ("trex.native.helpers:3:dynamic_import",)


def test_computation_is_deterministic_and_rejects_foreign_algorithms(repo):
    first = closure.compute(repo, ["trex.native.launch", "trex_demo.adapter"]).as_record()
    second = closure.compute(repo, ["trex_demo.adapter", "trex.native.launch"]).as_record()
    assert first == second
    with pytest.raises(closure.ClosureError, match="algorithm"):
        closure.verify(repo, {**first, "algorithm": "other"})


def test_real_repository_closure_is_computable():
    from pathlib import Path
    root = Path(closure.__file__).resolve().parents[2]
    bound = closure.compute(root, ["trex.qualification.closure"])
    assert set(bound.files) == {"trex/__init__.py", "trex/qualification/__init__.py",
                                "trex/qualification/closure.py"}
