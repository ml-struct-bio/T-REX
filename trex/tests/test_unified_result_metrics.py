"""Measured values keep their meaning through storage and panel consumption."""
import pytest

from trex.archive import Archive
from trex.panel import production_quality, strict_margin_quality
from trex.schemas import ResultRecord, to_jsonable


def result(metrics):
    return ResultRecord(result_id='measured', parent_ids=[], target_id='target',
        method_family='fixture', metrics=metrics,  gpu_h=0.25,
        exit_status='ok')


def test_archive_preserves_measured_zero_and_leaves_unmeasured_score_absent(tmp_path):
    record = result({'hotspot_contact_satisfaction': 0.0})
    archive = Archive(tmp_path / 'archive')
    archive.append(record)
    restored, = archive.iter_records(ResultRecord)
    assert to_jsonable(restored) == to_jsonable(record)
    assert restored.metrics['hotspot_contact_satisfaction'] == 0.0
    assert 'multi_verifier_agreement' not in restored.metrics
    assert 'metrics_calibrated' not in to_jsonable(restored)


@pytest.mark.parametrize('measured_zero,expected_bonus', [(False, 1.0), (True, 0.5)])
def test_panel_consumes_unified_scores_without_treating_absence_as_measured_zero(measured_zero, expected_bonus):
    metrics = {'pLDDT': 92.0, 'iPAE': 0.20, 'binder_scRMSD': 1.10,
               'hotspot_contact_satisfaction': 1.0}
    if measured_zero:
        metrics['multi_verifier_agreement'] = 0.0
    record = result(metrics)
    assert production_quality(record) == pytest.approx(
        0.85 * strict_margin_quality(record) + 0.15 * expected_bonus)
