"""A mutable installation symlink must not retarget an approved executable."""
import json

import pytest

from trex import campaign_entry as ce
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


def test_claude_version_target_survives_installer_symlink_update(target_campaign, tmp_path):
    definition = ce.load_definition(target_campaign())
    run = tmp_path / 'run'
    run.mkdir()
    versions = tmp_path / 'versions'
    versions.mkdir()
    old = versions / '2.1.284'
    new = versions / '2.1.285'
    for path, version in ((old, '2.1.284'), (new, '2.1.285')):
        path.write_text(f'#!/bin/sh\nprintf "%s\\n" "{version} (Claude Code)"\n')
        path.chmod(0o755)
    link = tmp_path / 'claude'
    link.symlink_to(old)
    resolved = ce.bind_runtime_executables(definition, run, {'TREX_CLAUDE_BINARY': str(link)})
    assert resolved['claude_binary'] == str(old.resolve())
    binding = json.loads((run / ce.FILES['executables']).read_text())['executables']['claude_binary']
    assert binding['version'] == '2.1.284 (Claude Code)'
    link.unlink()
    link.symlink_to(new)
    ce.check_runtime_executables(run, required=True, names={'claude_binary'})
    old.write_text('#!/bin/sh\nexit 1\n')
    with pytest.raises(ValueError, match='Bound runtime executable changed'):
        ce.check_runtime_executables(run, required=True, names={'claude_binary'})
