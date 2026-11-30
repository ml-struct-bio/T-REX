"""Measured-axis summary preserves actual zero and missing values."""
from dataclasses import fields
import pytest
from trex.schemas import AxisStat,ResultRecord,to_jsonable

@pytest.mark.parametrize("values,expected", [([0.,0.,95.],0.), ([92.,94.,96.],94.), ([],None)])
def test_axis_keeps_one_measured_median_with_zero_and_missing_distinct(values, expected):
    from trex.evidence_reducer import ReducerConfig, build_axis_stat
    records = [ResultRecord(str(i), [], "target_A", "complexa_beam", {"pLDDT":value}, 0., "ok")
               for i,value in enumerate(values)]
    stat = build_axis_stat(records, "pLDDT", ReducerConfig())
    assert stat.median_raw == expected and stat.n == len(values)
    assert "median_calibrated" not in to_jsonable(stat)
    assert not hasattr(stat, "median_calibrated") and len(fields(AxisStat)) == 11
