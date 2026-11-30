"""Read the canonical kind of a current document without mutation."""
from typing import Any, Mapping


def document_schema(document: Mapping[str, Any]) -> str | None:
    """Read the current schema key; unsupported documents are not converted."""
    value = document.get("schema")
    if value is not None and not isinstance(value, str):
        raise ValueError("Document schema must be a string or null")
    return value
