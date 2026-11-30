"""PH-P1 fixture detection must not flag a real evaluator.

The real AF2 evaluator provenance lists AlphaFold's own
``colabdesign/af/alphafold/model/tf/shape_placeholders.py``; a substring search of the whole provenance
for "placeholder" would refuse every real canonical L control as synthetic, so no PH-P1 receipt could
be built from real controls. Synthetic/fixture provenance must still be refused.
"""
from __future__ import annotations

from trex.identity import digest
from trex.proton import ph_p1_qualification as q

REAL = {"source_files": {"colabdesign/af/alphafold/model/tf/shape_placeholders.py": digest("a"),
                         "colabdesign/af/model.py": digest("b")},
        "runner_files": {"af2_refilter_runner.py": digest("c")},
        "weights": {"params_model_1_multimer_v3.npz": {"sha256": digest("d")}},
        "source_sha256": digest("e")}


def markers(provenance):
    return q._fixture_markers({"evaluator_provenance": provenance})


def test_real_af2_source_file_names_are_not_fixture_markers():
    assert markers(REAL) == []


def test_synthetic_or_declared_fixture_provenance_is_still_refused():
    assert markers({"source_files": {}, "runner_files": {"fixture": "synthetic"}, "weights": {"fixture": "synthetic"}})
    assert "runner_files_fixture.py_named_as_a_marker" in markers({**REAL, "runner_files": {"fixture.py": digest("c")}})
    assert "weights_w_not_a_sha256" in markers({**REAL, "weights": {"w": {"sha256": "dummy"}}})
    assert "source_files_x.py_not_a_sha256" in markers({**REAL, "source_files": {"x.py": "placeholder"}})
    assert "provenance_synthetic_mentions_a_marker" not in markers(REAL)
    assert "provenance_declares_synthetic" in markers({**REAL, "synthetic": True})
    assert "provenance_source_sha256_mentions_a_marker" in markers({**REAL, "source_sha256": "fixture"})
