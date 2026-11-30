"""A report is derived output; the source archive stays untouched."""
import json

import pytest

from trex.cli import main
from trex.reporting.cli import default_report_directory
from trex.reporting.view import read_files
from trex.tests.fixtures.live_campaign_view import archive  # noqa: F401


@pytest.mark.parametrize("use_run", [True, False])
def test_default_report_is_inside_run_and_outside_archive(archive, use_run, capsys):
    before = read_files(archive)
    supplied = archive.parent if use_run else archive
    assert main(["report", str(supplied), "--tick", "middle"]) == 0
    outputs = list((archive.parent / "reports").iterdir())
    assert len(outputs) == 1
    output = outputs[0]
    assert (output / "index.html").is_file()
    data = json.loads((output / "report.json").read_text())
    assert data["archive"] == str(archive.resolve())
    assert [call["tick_id"] for call in data["exact_calls"]] == ["middle"]
    assert str(output / "index.html") in capsys.readouterr().out
    assert read_files(archive) == before


def test_repeated_default_reports_keep_both_captures(archive):
    before = read_files(archive)
    assert main(["report", str(archive.parent)]) == 0
    first = next((archive.parent / "reports").iterdir())
    saved = (first / "report.json").read_bytes()
    assert main(["report", str(archive)]) == 0
    assert len(list((archive.parent / "reports").iterdir())) == 2
    assert (first / "report.json").read_bytes() == saved
    assert read_files(archive) == before


def test_direct_archive_uses_its_own_sibling_report_directory(archive):
    direct = archive.with_name("direct-campaign")
    archive.rename(direct)
    before = read_files(direct)
    assert main(["report", str(direct)]) == 0
    reports = list((direct.parent / "direct-campaign-reports").iterdir())
    assert len(reports) == 1 and (reports[0] / "index.html").is_file()
    assert not (direct / "reports").exists()
    assert read_files(direct) == before


def test_explicit_destination_stays_supported(archive, tmp_path):
    output = tmp_path / "chosen-report"
    before = read_files(archive)
    assert main(["report", str(archive.parent), str(output)]) == 0
    assert (output / "index.html").is_file()
    assert not (archive.parent / "reports").exists()
    assert read_files(archive) == before


def test_default_symlink_into_archive_is_refused(archive):
    (archive.parent / "reports").symlink_to(archive, target_is_directory=True)
    before = read_files(archive)
    assert main(["report", str(archive.parent)]) == 2
    assert read_files(archive) == before
    assert not any(p.is_dir() for p in archive.iterdir())


def test_selecting_default_path_does_not_write_anything(tmp_path):
    archive = tmp_path / "run" / "archive"
    path = default_report_directory(archive.parent, archive)
    assert path.parent == tmp_path / "run" / "reports"
    assert not path.parent.exists()
