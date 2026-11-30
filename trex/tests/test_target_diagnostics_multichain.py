"""Target diagnostics on a homo-oligomer target (trimer A/B/C + binder D).

If geometry() identified the complex with the one-protomer context sequence, every
target-diagnostic report would fail with "Output must preserve every physical target chain
and one binder". The context declares chain_ids + copies; the identity check needs every
physical chain.
"""
import hashlib
import json

import pytest

from trex.methods.contracts import complex_identity
from trex.target_context import load_context
from trex.target_diagnostics import geometry

from trex.tests.fixtures.target_diagnostics_multichain import (  # noqa: F401
    PROTOMER,
    _atom,
    _complex,
    _context,
)


def test_the_one_protomer_identity_is_the_reproduced_live_failure(tmp_path):
    path = _complex(tmp_path / "complex.pdb")
    with pytest.raises(ValueError, match="Output must preserve every physical target chain and one binder"):
        complex_identity(path, PROTOMER)


def test_multichain_context_computes_contacts_his_and_mouse_identity_over_all_chains(tmp_path):
    context = _context(tmp_path)
    identity, metrics, detail = geometry(_complex(tmp_path / "complex.pdb"), context)
    assert identity["target_chain"] == "A,B,C" and identity["binder_chain"] == "D"
    assert metrics["heavy_atom_pairs_5A"] > 0
    # Contacts are chain-labelled (labels are observation identifiers only).
    assert set(detail["target_contact_reference_positions_5A"]) <= {f"{c}:{p}" for c in "ABC" for p in (25, 26, 27)}
    assert "B:27" in detail["target_contact_reference_positions_5A"]
    # H27 has side-chain N atoms on every copy; the metric is the minimum over copies.
    assert metrics["h27_min_binder_distance_A"] < 4.0 and metrics["h27_acid_partner_count_4A"] == 1
    assert detail["histidine_acid_contacts"][0]["target_chain"] == "B"
    assert sorted(detail["histidine_sidechains_missing"]) == ["A:26", "B:26", "C:26"]
    assert "h26_min_binder_distance_A" not in metrics
    # Human-mouse identity is computed (was never reached: geometry raised first).
    assert 0.0 <= metrics["human_mouse_interface_identity"] <= 1.0
    assert "human_mouse_interface_alignment_coverage" in metrics


def test_chain_renaming_does_not_change_multichain_metrics(tmp_path):
    context = _context(tmp_path)
    path = _complex(tmp_path / "complex.pdb")
    renamed = tmp_path / "renamed.pdb"
    text = path.read_text()
    renamed.write_text(text.replace(" A  ", " X  ").replace(" D   ", " Q   "))
    assert geometry(path, context)[1] == geometry(renamed, context)[1]


def test_histidine_protonation_assumptions_use_only_the_declared_target_ph(tmp_path):
    """A context that declares no assay pH yields no assumed fractions; the earlier target-frame pH pair
    (6.5/7.4) is never assumed for a context without ph_values."""
    declared = _context(tmp_path)
    detail = geometry(_complex(tmp_path / "complex.pdb"), declared)[2]
    assert {(a["ph_low"], a["ph_high"]) for a in detail["histidine_protonation_assumptions"]} == {(6.0, 7.4)}
    undeclared = json.loads(json.dumps(declared))
    undeclared["diagnostics"].pop("ph_values")
    detail = geometry(_complex(tmp_path / "complex2.pdb"), undeclared)[2]
    assert detail["histidine_protonation_assumptions"] == []
