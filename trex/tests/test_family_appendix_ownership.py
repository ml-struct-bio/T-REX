"""Prose relocation may not change wording or the surrounding scoring branches."""
import ast
import hashlib
import inspect
import json
from pathlib import Path

from trex import planner
from trex.prompt_resources import text


def _canonical(node):
    """Version-independent AST text: node types and fields, omitting empty optional fields.

    ``ast.dump`` differs between supported Pythons (3.12 adds ``FunctionDef.type_params``;
    3.13 omits empty fields by default), so the receipt hashes this form. Positions are
    not fields and are never included.
    """
    if isinstance(node, ast.AST):
        fields = [f"{name}={_canonical(value)}" for name, value in ast.iter_fields(node)
                  if value is not None and value != []]
        return f"{type(node).__name__}({', '.join(fields)})"
    if isinstance(node, list):
        return "[" + ", ".join(_canonical(item) for item in node) + "]"
    return repr(node)


