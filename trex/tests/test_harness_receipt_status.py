"""A qualification harness never self-issues a ``status=qualified`` method receipt.

Only ``trex campaign method-receipt`` with an explicit reviewer (and its default-containment
check) issues ``qualified``; ``qualify_denovo_loop.py`` and ``qualify_campaign_loop.py`` never write
``<family>_qualified.json`` with status ``qualified``, not even after a passed loop or shakedown.
"""
from __future__ import annotations

import ast
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _qualified_literals(path):
    hits = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (isinstance(key, ast.Constant) and key.value == "status"
                        and isinstance(value, ast.Constant) and value.value == "qualified"):
                    hits.append(node.lineno)
    return hits


def test_no_qualification_harness_writes_a_qualified_receipt():
    harnesses = sorted(SCRIPTS.glob("qualify_*.py"))
    assert any(p.name == "qualify_denovo_loop.py" for p in harnesses)
    offenders = {p.name: _qualified_literals(p) for p in harnesses if _qualified_literals(p)}
    assert offenders == {}


def test_feedback_loops_record_qualification_only_evidence():
    for name in ("qualify_denovo_loop.py", "qualify_campaign_loop.py"):
        text = (SCRIPTS / name).read_text()
        assert '"status": "qualification_only"' in text and "_feedback_evidence.json" in text
        assert "_qualified.json" not in text
