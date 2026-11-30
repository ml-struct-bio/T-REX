"""Read existing archive identities for imports; paths never establish identity."""
from pathlib import Path
from .identity import archive_uuid, require_digest


def resolve_import_namespace(source, *, result_records_sha256):
    """Use the source archive's recorded UUID without writing or inventing one."""
    require_digest(result_records_sha256)
    return {"archive_id": archive_uuid(Path(source)), "kind": "native_archive_uuid"}
