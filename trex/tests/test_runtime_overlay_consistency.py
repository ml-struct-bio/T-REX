"""The runtime overlay patches, their manifest and the reviewed campaign stack agree.

``trex.runtime_overlays`` applies a patch and only then compares each file with its ``after_sha256``,
so a new-file hunk that drifts from the manifest would surface only on a backend checkout. These
tests rebuild every new-file hunk from the packaged patch, and check that the reviewed stack (what
``--verify-backend-revisions`` compares an installation with) pins exactly the overlay results.
"""
import hashlib
import json
from pathlib import Path

import pytest

from trex.runtime_overlays import manifest

ROOT = Path(__file__).resolve().parents[2]
OVERLAYS = manifest()["overlays"]


def new_file_hunks(patch: str) -> dict[str, bytes]:
    """``path -> bytes`` of every file a git patch creates (``--- /dev/null``)."""
    created, lines, index = {}, patch.split("\n"), 0
    while index < len(lines):
        if lines[index] == "--- /dev/null" and lines[index + 1].startswith("+++ b/"):
            path = lines[index + 1][len("+++ b/"):]
            header = lines[index + 2]
            assert header.startswith("@@ -0,0 +1,") and header.endswith(" @@"), header
            count = int(header[len("@@ -0,0 +1,"):-len(" @@")])
            body = lines[index + 3:index + 3 + count]
            assert all(line.startswith("+") for line in body), path
            text = "\n".join(line[1:] for line in body)
            missing_newline = lines[index + 3 + count] == "\\ No newline at end of file"
            created[path] = (text if missing_newline else text + "\n").encode()
            index += 3 + count
        else:
            index += 1
    return created


@pytest.mark.parametrize("name", sorted(OVERLAYS))
def test_every_new_file_hunk_rebuilds_to_its_after_sha256(name):
    spec = OVERLAYS[name]
    patch = (ROOT / "trex/data/external/patches" / spec["patch"]).read_text()
    created = new_file_hunks(patch)
    new_files = {path for path, hashes in spec["files"].items() if hashes["before_sha256"] is None}
    assert set(created) == new_files
    for path, data in created.items():
        assert hashlib.sha256(data).hexdigest() == spec["files"][path]["after_sha256"], path


def test_the_reviewed_stack_pins_the_overlay_results():
    stack = json.loads((ROOT / "trex/data/config/reproducibility/campaign_stack.json").read_text())
    shared = sorted(set(stack["components"]) & set(OVERLAYS))
    assert shared, "no stack component has a runtime overlay"
    for name in shared:
        component, overlay = stack["components"][name], OVERLAYS[name]
        assert component["git_commit"] == overlay["base_commit"], name
        reviewed = component.get("reviewed_source_sha256", {})
        # Every file an overlay writes is pinned, so --verify-backend-revisions checks all of them.
        assert set(overlay["files"]) <= set(reviewed), (name, sorted(set(overlay["files"]) - set(reviewed)))
        for path in sorted(overlay["files"]):
            assert reviewed[path] == overlay["files"][path]["after_sha256"], (name, path)


def test_the_complexa_stack_pins_all_eight_overlay_files_in_both_copies():
    copies = [json.loads((ROOT / base / "reproducibility/campaign_stack.json").read_text())
              for base in ("config", "trex/data/config")]
    assert copies[0] == copies[1]
    reviewed = copies[0]["components"]["proteina_complexa"]["reviewed_source_sha256"]
    assert len(OVERLAYS["proteina_complexa"]["files"]) == 8
    assert {path: reviewed[path] for path in OVERLAYS["proteina_complexa"]["files"]} == {
        path: hashes["after_sha256"] for path, hashes in OVERLAYS["proteina_complexa"]["files"].items()}
