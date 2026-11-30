"""Hotspot conditioning and site status on a C3 homotrimer target.

* Sequence-only families (ESMFold2-design) receive one hotspot per interchangeable copy, so a
  hotspot pair never spans two copies of the homotrimer (a two-cleft epitope).
* ``af2_site_status`` measures every C3-equivalent image of the configured cleft, so a binder in
  an equivalent cleft is not reported ``off_site_gt_10A``.
* The target-aligned binder RMSD diagnostic stays off where the strict RMSD is already in the
  target frame; the self-aligned fit is the diagnostic the planner sees.

Synthetic fixtures only (a genuinely chiral C3 homotrimer built from one protomer and
its two rotations); no GPU, native method, model or LLM run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from trex.tests.fixtures.observation_structures import LOCAL, TARGET_SEQUENCE, rot_z, write_pdb

ROOT = Path(__file__).resolve().parents[2]


def _profile(monkeypatch, goal=None, observation=None):
    for key, value in (("TREX_CAMPAIGN_GOAL_PROFILE", goal), ("TREX_CANONICAL_OBSERVATION_PROFILE", observation)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)


# --------------------------------------------------------------------------- ESM hotspot pair

def _identity(path, chains):
    from trex.methods.contracts import target_identity
    return target_identity(path, chains)


def _esm_launch(tmp_path, chains, hotspots, *, sequences=None):
    """A launch manifest shaped like ``trex.methods.adapters.build_launch`` writes it."""
    from trex.methods.contracts import translate_hotspots
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = {}
    for index, chain in enumerate(chains):
        sequence = (sequences or {}).get(chain, TARGET_SEQUENCE)
        rows[chain] = [(i + 1, aa, {name: np.asarray(offset) + (0.0, 0.0, 3.8 * i + 100.0 * index)
                                    for name, offset in LOCAL.items() if not (name == "CB" and aa == "G")})
                       for i, aa in enumerate(sequence)]
    path = write_pdb(tmp_path / "target.pdb", rows)
    target = _identity(path, list(chains))
    return {"target": target, "hotspots_author": list(hotspots),
            "hotspots_sequence": translate_hotspots(list(hotspots), target),
            "length_range": [50, 50], "count": 1, "seed": 7,
            "runtime": {"repo": str(tmp_path)}}


def test_sequence_only_families_get_one_hotspot_per_interchangeable_copy(tmp_path):
    """Homotrimer: the second copy's hotspot is dropped and recorded."""
    from trex.methods.catalog import import_plugin
    adapter = import_plugin("trex_esmfold2.adapter")
    launch = _esm_launch(tmp_path, "ABC", ("A11", "C7"))
    # The manifest itself is untouched: structure-conditioned families keep both.
    assert launch["hotspots_sequence"] == ["M11", "K35"]
    kept, dropped = adapter.sequence_only_hotspots(launch)
    assert kept == ["M11"]
    # The receipt names the anchor chain of the *sequence group*, and says plainly that
    # this residue is not conditioned on: "A" must not be
    # read as "residue 70 of chain A", which is a different cleft image from A110.
    assert dropped == [{"hotspot_author": "C7", "hotspot_sequence": "K35",
                        "anchor_chain_of_sequence_group": "A",
                        "residue_no_longer_conditioned": "C7",
                        "same_epitope_as_chain": "A"}]
    # Order decides the anchor, never a hard-coded chain: the first hotspot wins.
    assert adapter.sequence_only_hotspots(_esm_launch(tmp_path, "ABC", ("C7", "A11")))[0] == ["K35"]
    # Several hotspots on one copy are all well posed and all kept.
    assert adapter.sequence_only_hotspots(_esm_launch(tmp_path, "ABC", ("A11", "A7")))[0] == ["M11", "K7"]
    # Hotspots on a non-first copy are kept as they are (never emptied).
    assert adapter.sequence_only_hotspots(_esm_launch(tmp_path, "ABC", ("C7",)))[0] == ["K35"]


def test_target_frame_and_hetero_oligomer_conditioning_is_bit_for_bit_unchanged(tmp_path):
    from trex.methods.catalog import import_plugin
    adapter = import_plugin("trex_esmfold2.adapter")
    single = _esm_launch(tmp_path / "one", "A", ("A11", "A7"))
    assert adapter.sequence_only_hotspots(single) == (single["hotspots_sequence"], [])
    hetero = _esm_launch(tmp_path / "two", "AB", ("A11", "B7"),
                         sequences={"B": "WYKLEVRACDGHIM"})
    assert adapter.sequence_only_hotspots(hetero) == (hetero["hotspots_sequence"], [])


OVERLAY = '''
from trex_esmfold2.constants import HERO_CRITICS, INVERSION_MODELS, SCALING_CRITICS

MUTABLE_TOKEN = "X"
STEPS = 150
CALLS = []


class ESMFold2Design:
    inversion_model_names = list(INVERSION_MODELS)
    hero_critic_hf_paths = list(HERO_CRITICS)
    scaling_critic_hf_paths = list(SCALING_CRITICS)

    def load(self, use_scaling_critics=False):
        self.loaded = use_scaling_critics

    def design(self, **kwargs):
        CALLS.append(kwargs)
        raise RuntimeError("stub_design_reached")
'''


def test_run_design_passes_the_narrowed_hotspot_set_to_the_pinned_model(tmp_path, monkeypatch):
    """End to end through the plugin: the model call itself never sees the second copy."""
    import sys

    from trex.methods.catalog import import_plugin
    native = import_plugin("trex_esmfold2.native")
    overlay = tmp_path / "binder_design.py"
    overlay.write_text(OVERLAY)
    monkeypatch.syspath_prepend(str(ROOT / "plugins/trex-esmfold2/src"))
    launch = _esm_launch(tmp_path, "ABC", ("A11", "C7"))
    launch["runtime"]["design_source_overlay"] = str(overlay)
    launch["family"] = "esmfold2_design"
    with pytest.raises(RuntimeError, match="stub_design_reached"):
        native.run_design(tmp_path, launch)
    calls = sys.modules["trex_pinned_esm_design"].CALLS
    assert len(calls) == 1 and calls[0]["target_hotspot_ids"] == ["M11"]
    assert calls[0]["target_sequence"] == launch["target"]["sequence"]


# --------------------------------------------------------------------------- C3-equivalent clefts

#: Residue indexes (0-based) of the two hotspots inside one protomer. They sit at
#: different heights and at the same angular position, so together they form one cleft.
P_INDEX, Q_INDEX = 10, 8
#: The configured cleft sits at this angle; its rotation images at +120 and +240.
CLEFT_ANGLE = 60.0


def _c3_complex(numbers, *, binder_angle, binder_radius=12.0):
    """A genuinely chiral C3 homotrimer (one protomer rotated by 0/120/240) plus a binder.

    Every residue sits on the protomer axis except the two hotspot residues, which are
    rotated to ``CLEFT_ANGLE`` (``P_INDEX``) and to the opposite face (``Q_INDEX``). So the
    cleft of chain X at ``CLEFT_ANGLE`` is formed by ``X_p`` and by ``Y_q`` of the chain
    120 degrees behind it, exactly as A110 pairs with C70 and never with B70.
    """
    local = []
    for i, aa in enumerate(TARGET_SEQUENCE):
        phi = CLEFT_ANGLE if i == P_INDEX else 180.0 if i == Q_INDEX else 0.0
        local.append((numbers[i], aa, rot_z(phi) @ np.array([8.0, 0.0, 3.8 * i])))
    chains = {label: [(number, aa, {name: rot_z(angle) @ (xyz + np.asarray(offset))
                                    for name, offset in LOCAL.items() if not (name == "CB" and aa == "G")})
                      for number, aa, xyz in local]
              for label, angle in (("A", 0.0), ("B", 120.0), ("C", 240.0))}
    chains["D"] = [(j + 1, aa, {name: rot_z(binder_angle) @ (np.array([binder_radius, 0.0, 30.4 + 3.8 * j])
                                                             + np.asarray(offset))
                                for name, offset in LOCAL.items()})
                   for j, aa in enumerate("WYK")]
    return chains


def _c3_report(tmp_path, *, binder_angle=CLEFT_ANGLE, binder_radius=12.0,
               observation_profile=None, native_rmsd=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    author = list(range(6, 6 + len(TARGET_SEQUENCE)))
    geometry = dict(binder_angle=binder_angle, binder_radius=binder_radius)
    write_pdb(tmp_path / "af2_input.pdb", _c3_complex(author, **geometry))
    write_pdb(tmp_path / "pred.pdb", _c3_complex(list(range(1, len(TARGET_SEQUENCE) + 1)), **geometry))
    report = {"input_pdb": "af2_input.pdb", "target_chain": "A,B,C", "binder_chain": "D",
              "metric_scope": {"physical_export_lengths": [14, 14, 14, 3]},
              "metrics": {"plddt": .93, "i_pae": .12, "binder_scrmsd_ca": .52, "iptm": .8,
                          "predicted_pdb": "pred.pdb"}}
    if observation_profile:
        report["observation_profile"] = observation_profile
    if native_rmsd is not None:
        report["native_metrics"] = {"binder_scrmsd_ca": native_rmsd}
    (tmp_path / "af2_refilter_result.json").write_text(json.dumps(report))
    return tmp_path


def _parse(directory, hotspots=(), target_chains="A,B,C"):
    from trex.output_parsers.af2_refilter import parse_af2_refilter_output
    from trex.output_parsers.types import ParserContext
    ctx = ParserContext(target_id="t", runtime_bucket_id="rb", candidate_id="c", parent_ids=["c"],
                        method_family="structure_refilter", parent_result_id="p",
                        target_chains_csv=target_chains, binder_chain="D", hotspots=tuple(hotspots))
    return parse_af2_refilter_output(directory, ctx)[0]


#: The configured pair, in input (author) numbering: chain B's p residue and chain A's q
#: residue. Its second rotation image is A_p/C_q, the cleft the binder actually occupies.
CONFIGURED = (f"B{6 + P_INDEX}", f"A{6 + Q_INDEX}")
IMAGE_2 = (f"A{6 + P_INDEX}", f"C{6 + Q_INDEX}")
#: The same two residues in the prediction's own numbering (input numbering minus 5).
IMAGE_2_PREDICTED = (f"A{1 + P_INDEX}", f"C{1 + Q_INDEX}")


def test_configured_labels_alone_call_an_equivalent_cleft_off_site(tmp_path, monkeypatch):
    """Measured on the configured labels alone, a binder in an equivalent cleft is > 10 A away."""
    from trex.af2_chain_identity import hotspot_min_heavy_atom_distance
    _profile(monkeypatch, "structural_campaign", None)
    directory = _c3_report(tmp_path)
    prediction = directory / "pred.pdb"
    configured = [hotspot_min_heavy_atom_distance(prediction, "D", f"{t[0]}{int(t[1:]) - 5}") for t in CONFIGURED]
    engaged = [hotspot_min_heavy_atom_distance(prediction, "D", token) for token in IMAGE_2_PREDICTED]
    assert min(configured) > 10.0, configured  # configured labels alone: off_site_gt_10A
    assert max(engaged) <= 5.0, engaged        # where the binder actually is


def test_site_status_uses_the_c3_images_and_names_the_engaged_one(tmp_path, monkeypatch):
    monkeypatch.delenv("TREX_AF2_HOTSPOTS", raising=False)
    _profile(monkeypatch, "structural_campaign", None)
    directory = _c3_report(tmp_path)
    record = _parse(directory, CONFIGURED)
    assert record.bins["af2_residue_numbering"] == "verified_runner_segment_order"
    assert record.bins["af2_site_status"] == "direct_contact_5A@c3_image_2"
    assert record.bins["af2_site_cleft_engaged"] == ",".join(IMAGE_2)
    # Every evaluated image is kept for forensics; the engaged pair is the close one.
    distances = json.loads(record.bins["af2_site_distances_A"])
    assert set(distances) == {f"{c}{n}" for c in "ABC" for n in (6 + P_INDEX, 6 + Q_INDEX)}
    assert max(distances[token] for token in IMAGE_2) <= 5.0
    assert record.metrics["af2_hotspot_direct_contact_5A"] == 1.0
    assert record.metrics["af2_hotspot_min_heavy_distance_A"] == min(distances[t] for t in IMAGE_2)


def test_the_configured_cleft_keeps_the_plain_label_and_an_empty_site_stays_off_site(tmp_path, monkeypatch):
    monkeypatch.delenv("TREX_AF2_HOTSPOTS", raising=False)
    _profile(monkeypatch, "structural_campaign", None)
    # Binder in the configured cleft: image 0, so the plain three-label vocabulary stands.
    at_site = _parse(_c3_report(tmp_path / "configured", binder_angle=CLEFT_ANGLE + 120.0), CONFIGURED)
    assert at_site.bins["af2_site_status"] == "direct_contact_5A"
    assert at_site.bins["af2_site_cleft_engaged"] == ",".join(CONFIGURED)
    # Symmetry never excuses a binder that is at no cleft at all: taking the minimum over
    # the images is permissive about which copy, never about whether it is bound.
    away = _parse(_c3_report(tmp_path / "away", binder_radius=34.0), CONFIGURED)
    assert away.bins["af2_site_status"].startswith("off_site_gt_10A")


def test_single_chain_targets_have_no_images_and_are_unchanged(tmp_path, monkeypatch):
    from trex.output_parsers.af2_refilter import equivalent_cleft_images
    _profile(monkeypatch, "target_frame_campaign", None)
    chain_map = {"target_chains": ["A"], "sequence_sha256": {"A": "x", "B": "y"}, "binder_chain": "B"}
    ctx = type("C", (), {"target_chains_csv": "A"})()
    assert equivalent_cleft_images(("A370", "A433"), {"target_chain": "A"}, chain_map, ctx) == [("A370", "A433")]
    # A hetero-oligomer has interchangeable nothing: the configured labels stand.
    hetero = {"target_chains": ["A", "B"], "sequence_sha256": {"A": "x", "B": "y"}, "binder_chain": "C"}
    assert equivalent_cleft_images(("A370",), {"target_chain": "A,B"}, hetero,
                                   type("C", (), {"target_chains_csv": "A,B"})()) == [("A370",)]


# --------------------------------------------------------------------------- relocation diagnostic

def test_target_aligned_binder_rmsd_is_exposed_as_a_diagnostic_on_modern_rows(tmp_path, monkeypatch):
    monkeypatch.delenv("TREX_AF2_HOTSPOTS", raising=False)
    _profile(monkeypatch, "structural_campaign", "canonical_af2_binder_aligned")
    record = _parse(_c3_report(tmp_path, observation_profile="canonical_af2_binder_aligned", native_rmsd=44.058), CONFIGURED)
    # The strict axis is the target frame, so this diagnostic -- which exists ONLY to
    # compensate for a self-aligned strict axis -- stays off rather than duplicating
    # the strict value as a bin.
    assert "af2_target_aligned_binder_rmsd_A" not in record.bins
    assert "af2_target_aligned_binder_rmsd_A" not in record.metrics
    rmsd = [value for key, value in record.metrics.items() if key.endswith("binder_scRMSD")]
    assert rmsd and all(value == pytest.approx(.52) for value in rmsd)


def test_the_diagnostic_bins_render_and_stay_out_of_the_target_frame_prompt(monkeypatch):
    from trex import campaign_contract
    from trex.decision_context import KEEP_BINS, _row_bins
    # The self-aligned fit is the diagnostic row bin. The target-aligned bin
    # name stays in KEEP_BINS so historical rows still render.
    assert "af2_target_aligned_binder_rmsd_A" in KEEP_BINS
    assert "af2_self_aligned_binder_rmsd_A" in KEEP_BINS
    assert _row_bins({"af2_self_aligned_binder_rmsd_A": "0.52", "af2_site_distances_A": "{}"}) == {
        "af2_self_aligned_binder_rmsd_A": "0.52"}
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    assert "af2_self_aligned_binder_rmsd_A" not in campaign_contract.system_prompt("planner")


def test_target_frame_rows_get_no_diagnostic_because_their_strict_rmsd_is_target_aligned(tmp_path, monkeypatch):
    from trex.output_parsers.af2_refilter import target_aligned_binder_rmsd
    _profile(monkeypatch, "target_frame_campaign", "canonical_af2_target_aligned")
    assert target_aligned_binder_rmsd({"observation_profile": "canonical_af2_target_aligned",
                                       "native_metrics": {"binder_scrmsd_ca": 44.058}}) is None
    # Legacy rows have no canonical observation profile and therefore no diagnostic.
    assert target_aligned_binder_rmsd({"native_metrics": {"binder_scrmsd_ca": 44.058}}) is None
    # Missing or nonfinite stays missing; never a fabricated 0.
    assert target_aligned_binder_rmsd({"observation_profile": "canonical_af2_binder_aligned"}) is None
    assert target_aligned_binder_rmsd({"observation_profile": "canonical_af2_binder_aligned",
                                       "native_metrics": {"binder_scrmsd_ca": float("nan")}}) is None
    # The binder-aligned diagnostic reads the audited pose diagnostic only, never the
    # native input-frame loss.
    assert target_aligned_binder_rmsd({"observation_profile": "canonical_af2_binder_aligned",
                                       "native_metrics": {"binder_scrmsd_ca": 16.2}}) is None


# --------------------------- C3 cleft-image selection

def test_a_symmetry_image_never_makes_the_reported_contact_worse(tmp_path, monkeypatch):
    """The image is selected by max-of-min but the label is read off by min inside it,
    and those two statistics can disagree: a configured cleft at (3.0, 14.5) A loses the
    max test to an image at (11.0, 14.0) A, which would label the row ``off_site_gt_10A``
    instead of ``direct_contact_5A``. The configured cleft wins when it is closer."""
    import trex.output_parsers.af2_refilter as refilter

    monkeypatch.delenv("TREX_AF2_HOTSPOTS", raising=False)
    _profile(monkeypatch, "structural_campaign", None)
    directory = _c3_report(tmp_path)
    # Configured = (B_p, A_q); image 1 = (C_p, B_q); image 2 = (A_p, C_q).
    forced = {f"B{1 + P_INDEX}": 3.0, f"A{1 + Q_INDEX}": 14.5,
              f"C{1 + P_INDEX}": 11.0, f"B{1 + Q_INDEX}": 14.0,
              f"A{1 + P_INDEX}": 30.0, f"C{1 + Q_INDEX}": 31.0}
    monkeypatch.setattr(refilter, "hotspot_min_heavy_atom_distance",
                        lambda path, binder, token: forced[token])
    record = _parse(directory, CONFIGURED)
    # max-of-min alone would pick image 1 (14.0 < 14.5) and report its min, 11.0 A.
    assert record.bins["af2_site_status"] == "direct_contact_5A"
    assert record.bins["af2_site_cleft_engaged"] == ",".join(CONFIGURED)
    assert record.metrics["af2_hotspot_min_heavy_distance_A"] == 3.0
    assert record.metrics["af2_hotspot_direct_contact_5A"] == 1.0
    # The selection statistic itself stays on the row, so the choice is reconstructible.
    assert json.loads(record.bins["af2_site_image_max_A"]) == [14.5, 14.0, 31.0]


def test_cleft_image_index_does_not_depend_on_the_chain_order(tmp_path, monkeypatch):
    """``@c3_image_k`` names the same cleft whatever order the caller passes the chains in.
    Image 0 is always the configured cleft."""
    from trex.observations.geometry import cleft_images

    hotspots = [("B", P_INDEX), ("A", Q_INDEX)]
    assert cleft_images(hotspots, ["A", "B", "C"]) == cleft_images(hotspots, ["C", "A", "B"])
    assert cleft_images(hotspots, ["B", "C", "A"])[0] == hotspots
