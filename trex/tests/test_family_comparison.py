"""Family comparison: a family that has SU can still be labelled below_best."""
from trex.evidence.family_comparison import compare


def test_a_family_with_su_can_be_below_best():
    # CbAgo L1-L4 seed 0: PXDesign 3 SU over 1.62 GPU-h next to RFD4 255 SU over 7.21 GPU-h.
    out = compare({"rfd4_proteina": {"native_gpu_h": 7.21, "canonical_evaluation_gpu_h": 0, "owned_su": 255},
                   "pxdesign": {"native_gpu_h": 1.62, "canonical_evaluation_gpu_h": 0, "owned_su": 3}})
    assert out["families"]["pxdesign"]["evidence"] == "below_best" and out["families"]["rfd4_proteina"]["evidence"] == "measured"
