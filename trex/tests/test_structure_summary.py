"""The deterministic structure summary of an archived canonical-L AF2 output."""
import hashlib

import numpy as np
import pytest

from trex import structure_summary as ss


from trex.tests.fixtures.structure_summary import _row  # noqa: F401


def test_summary_reads_pae_interface_and_record_bins(tmp_path):
    out = ss.summarize(_row(tmp_path))
    assert out["pae"]["binder_to_target_A"]["median"] == 5.0 and out["pae"]["target_to_binder_A"]["mean"] == 7.0
    assert out["pae"]["asymmetry_mean_A"] == 2.0
    interface = out["interface"]
    assert interface["binder_residues"] == 4 and interface["binder_length"] == 4
    assert interface["target_residues"] == 5 and interface["ca_pairs"] > 0  # target x=19.0 is 9.7 A away
    assert "ca_overlap_pairs_below_3A" not in out
    assert out["native_confidence"] == {"native_iptm": 0.81, "native_ptm": 0.9}
    assert out["record_bins"] == {"canonical_evaluation_class": "strict", "af2_site_status": "direct_contact_5A"}
    assert "target_residues_by_chain" not in interface  # no archived reference map in this fixture


def test_close_chains_keep_interface_metrics_without_a_3a_alert(tmp_path):
    out = ss.summarize(_row(tmp_path, offset=1.0))
    assert out["interface"]["binder_residues"] == 4
    assert "ca_overlap_pairs_below_3A" not in out


def test_a_changed_or_missing_confidence_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="differs"):
        ss.summarize(_row(tmp_path, sha="0" * 64))
    with pytest.raises(ValueError, match="no archived AF2 confidence"):
        ss.summarize({"artifacts": {}, "bins": {}})
