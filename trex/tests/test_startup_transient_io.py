"""A transient storage error must keep the existing restartable exit status."""
import errno
from pathlib import Path

import pytest


@pytest.mark.parametrize('error_number', [errno.EIO, errno.ESTALE, errno.ETIMEDOUT])
def test_transient_loading_io_is_not_permanent_preflight(tmp_path, monkeypatch, error_number):
    from trex.cli import main
    from trex.campaign import cli
    def unavailable(*args):
        raise OSError(error_number, 'temporary filesystem failure')
    monkeypatch.setattr(cli, 'load_campaign', unavailable)
    assert main(['design', str(tmp_path / 'campaign.yaml')]) == 2


def test_missing_input_remains_permanent_preflight(tmp_path, monkeypatch):
    from trex.cli import main
    from trex.campaign import cli
    def missing(*args):
        raise FileNotFoundError(errno.ENOENT, 'missing campaign input')
    monkeypatch.setattr(cli, 'load_campaign', missing)
    assert main(['design', str(tmp_path / 'campaign.yaml')]) == 4


def test_transient_yaml_read_survives_config_error_wrapping(tmp_path, monkeypatch):
    from trex.cli import main
    campaign = tmp_path / 'campaign.yaml'
    original = Path.read_bytes
    def unavailable(path):
        if path == campaign:
            raise OSError(errno.ESTALE, 'temporary filesystem failure')
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', unavailable)
    assert main(['design', str(campaign)]) == 2
