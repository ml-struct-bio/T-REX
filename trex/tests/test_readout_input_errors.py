"""`trex readout` names a wrong or unlaunched run directory instead of failing on a missing file."""
import json
from types import SimpleNamespace

import pytest

from trex import campaign_entry as ce


def test_a_directory_without_a_prepared_run_is_named(tmp_path):
    with pytest.raises(ce.PrepareError, match="is not a prepared run directory"):
        ce.readout(SimpleNamespace(run=str(tmp_path)))


def test_a_prepared_run_that_was_never_launched_is_named(tmp_path):
    (tmp_path / ce.FILES["controller_config"]).write_text(json.dumps({}))
    with pytest.raises(ce.PrepareError, match="has no archive: the run has not been launched"):
        ce.readout(SimpleNamespace(run=str(tmp_path)))
