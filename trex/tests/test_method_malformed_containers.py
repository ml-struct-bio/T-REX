"""Malformed JSON is a recorded parse failure, not a controller exception."""
import json
import pytest
from trex.methods import adapters
from trex.methods.contracts import write_json
from trex.tests.fixtures.evidence_methods import completed  # noqa: F401 fixture
from trex.tests.fixtures.method_output_integrity import refresh_marker


@pytest.mark.parametrize("part", ["launch", "marker", "files", "assessment"])
def test_invalid_container_type_is_value_error(completed, part):
    root, _, context = completed
    if part == "launch":
        write_json(root / "launch.json", [])
    elif part == "marker":
        write_json(root / "completed_0000.json", [])
    elif part == "files":
        path = root / "completed_0000.json"
        row = json.loads(path.read_text())
        row["files"] = []
        write_json(path, row)
    else:
        write_json(root / "assessment_0.json", [])
        refresh_marker(root)
    with pytest.raises(ValueError, match="Malformed method output"):
        adapters.parse_output(root, context)
