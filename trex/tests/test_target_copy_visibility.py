"""The target-copy waste must be visible to the LLM and cheap to refuse.

Background: the official Complexa binder config sets
``filter_samples_limit: 1000``, which with 16-128 samples per launch never binds, so
``complexa_best_of_n`` performs no reward-guided selection at all -- ``best_of_n_search``
returns every draw as a ``final``. Complexa's generator reproduces a contiguous C-terminal
fragment of a target protomer (backbone and sequence) on ~45% of raw draws for this
target; beam and fk_steering cull them at reward boundaries, ``best_of_n`` does not. The
official setup is deliberately kept, so the response is to make the cost visible and to
refuse the rows early:

* The invalid-final counts are broken out by rejection label and by family in the evidence
  both roles read. As a bare ``invalid_final_rows`` count, a family whose draws are 44% target
  fragments still looks cheap per admitted design, and the Planner can escalate it
  16 -> 64 -> 128 finals per launch.
* The copy is detected at the Complexa parser from the rewards CSV alone, skipping the
  durable archival copy.
"""
from __future__ import annotations

import csv

import pytest

from trex.execution.tranches import _invalid_final_labels
from trex.output_parsers.complexa import (_decode_aatype, _target_repeat_length,
                                          binder_is_target_copy)

# A tiny stand-in trimer: one 40-"residue" protomer repeated three times, then a binder,
# then the ALA pad, exactly the layout upstream `generate.py` writes.
PROTOMER = [(i * 7 + 3) % 20 for i in range(40)]
BINDER_NOVEL = [(i * 11 + 1) % 20 for i in range(20)]
BINDER_COPY = PROTOMER[-18:]          # a contiguous C-terminal fragment: the real failure
PAD = [0] * 6


def _row(binder):
    codes = PROTOMER * 3 + binder + PAD
    total = 3 * len(PROTOMER) + len(binder)
    return (",".join(str(c) for c in codes),
            f"/scratch/run/job_0_n_{total}_id_0_bon_orig0_r0/job_0_n_{total}_id_0_bon_orig0_r0.pdb")


# ---------------------------------------------------------------------------
# Detection from the rewards CSV alone
# ---------------------------------------------------------------------------

def test_fixb_a_contiguous_target_fragment_is_detected_from_the_csv_row():
    aatype, pdb = _row(BINDER_COPY)
    assert binder_is_target_copy(aatype, pdb) is True


def test_fixb_a_novel_binder_of_the_same_shape_is_not_flagged():
    aatype, pdb = _row(BINDER_NOVEL)
    assert binder_is_target_copy(aatype, pdb) is False


def test_fixb_the_aatype_column_is_the_comma_separated_integer_form_upstream_writes():
    assert _decode_aatype("3,10,17") == [3, 10, 17]
    for bad in (None, "", "   ", "3,10,x", "[3, 10]"):
        assert _decode_aatype(bad) is None


def test_fixb_the_target_block_is_the_largest_threefold_repeat():
    codes = PROTOMER * 3 + BINDER_NOVEL
    assert _target_repeat_length(codes, len(codes)) == len(PROTOMER)
    # A protomer that is itself a doubled motif must not resolve to the half-length.
    motif = [1, 2, 3, 4, 5]
    doubled = motif * 2
    codes = doubled * 3 + [9, 9, 9]
    assert _target_repeat_length(codes, len(codes)) == len(doubled)


@pytest.mark.parametrize("aatype,pdb", [
    ("", "job_0_n_140_id_0.pdb"),                       # no aatype
    (_row(BINDER_COPY)[0], "job_0_id_0.pdb"),           # no _n_ in the basename
    (_row(BINDER_COPY)[0], "job_0_n_99999_id_0.pdb"),   # declared length past the array
    ("1,2,3,4,5,6", "job_0_n_6_id_0.pdb"),              # no threefold repeat
])
def test_fixb_every_unverifiable_row_fails_closed_to_none(aatype, pdb):
    """None adds no bin and changes no behaviour: a row is never labelled on a guess."""
    assert binder_is_target_copy(aatype, pdb) is None


def test_fixb_a_heterogeneous_pad_is_refused_rather_than_sliced():
    codes = PROTOMER * 3 + BINDER_COPY + [0, 0, 5]
    total = 3 * len(PROTOMER) + len(BINDER_COPY)
    aatype = ",".join(str(c) for c in codes)
    assert binder_is_target_copy(aatype, f"job_0_n_{total}_id_0.pdb") is None


def test_fixb_containment_is_tested_in_integer_space_and_survives_renumbering():
    """Containment is invariant under an injective relabelling of the residue codes."""
    shift = lambda seq: [(c + 5) % 20 for c in seq]
    codes = shift(PROTOMER) * 3 + shift(BINDER_COPY) + PAD
    total = 3 * len(PROTOMER) + len(BINDER_COPY)
    assert binder_is_target_copy(",".join(str(c) for c in codes),
                                 f"job_0_n_{total}_id_0.pdb") is True


def test_fixb_a_short_binder_is_never_called_a_copy():
    """Uses the existing TARGET_COPY_MIN_LENGTH floor rather than a second rule."""
    short = PROTOMER[-6:]
    aatype, pdb = _row(short)
    assert binder_is_target_copy(aatype, pdb) is False


def test_fixb_the_parser_skips_the_archival_copy_and_says_so(tmp_path):
    from trex.output_parsers.complexa import parse_complexa_output
    from trex.output_parsers.types import ParserContext
    out = tmp_path / "out"
    (out / "preds").mkdir(parents=True)
    rows = []
    for name, binder in (("copy", BINDER_COPY), ("novel", BINDER_NOVEL)):
        aatype, _ = _row(binder)
        total = 3 * len(PROTOMER) + len(binder)
        pdb = out / "preds" / f"job_0_n_{total}_id_0_{name}.pdb"
        pdb.write_text("ATOM\nEND\n")
        rows.append({"pdb_path": str(pdb), "sample_type": "final", "aatype": aatype,
                     "af2folding_plddt_log": "0.9", "af2folding_i_pae": "0.2",
                     "af2folding_rmsd": "1.0"})
    csv_path = out / "rewards_search_binder_local_pipeline_0.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ctx = ParserContext(target_id="TRIMER_SITE_LOWER", runtime_bucket_id="b", candidate_id="c",
                        parent_ids=["c"], method_family="complexa_best_of_n",
                        artifact_archive_dir=str(tmp_path / "archive"))
    records = parse_complexa_output(out, ctx)
    assert len(records) == 2
    by_flag = {(r.bins or {}).get("binder_is_target_copy"): r for r in records}
    assert set(by_flag) == {"1", "0"}
    copied = by_flag["1"]
    # Nothing is silently dropped: the row is still emitted, with a reason.
    assert (copied.bins or {}).get("artifact_status") == "skipped_binder_is_target_copy"
    assert not (copied.artifacts or {}).get("pdb_path")
    assert (by_flag["0"].artifacts or {}).get("pdb_path")


# ---------------------------------------------------------------------------
# The breakdown the planner needs
# ---------------------------------------------------------------------------

def test_fixa_invalid_finals_are_counted_per_label_not_just_totalled():
    batch = {"invalid_finals": {
        "a": {"reason": "binder_is_target_copy"}, "b": {"reason": "binder_is_target_copy"},
        "c": {"reason": "exit_status=nonzero_exit"}, "d": {}}}
    assert _invalid_final_labels(batch) == {"binder_is_target_copy": 2,
                                            "exit_status=nonzero_exit": 1, "unlabelled": 1}
    assert _invalid_final_labels({}) == {}


def test_fixa_the_whole_archive_breakdown_is_by_family_and_by_label(tmp_path):
    from trex.execution.tranches import TrancheLedger
    ledger = object.__new__(TrancheLedger)
    state = {"batches": {
        "b1": {"method_family": "complexa_best_of_n", "final_rows": [{}] * 207,
               "invalid_finals": {str(i): {"reason": "binder_is_target_copy"} for i in range(161)}},
        "b2": {"method_family": "complexa_beam", "final_rows": [{}] * 62,
               "invalid_finals": {"x": {"reason": "binder_is_target_copy"},
                                  "y": {"reason": "exit_status=nonzero_exit"}}},
    }}
    ledger.read = lambda: state
    health = ledger.invalid_final_health()
    ledger.read = lambda: {"batches": {}}
    assert ledger.invalid_final_health(state=state) == health
    assert ledger.invalid_final_health()["by_family"] == {}
    bon = health["by_family"]["complexa_best_of_n"]
    assert bon["invalid_finals"] == 161 and bon["admitted_finals"] == 207
    # The measured live figure: 161 of 368 admitted best_of_n designs were fragments.
    assert bon["invalid_share"] == pytest.approx(161 / 368)
    assert bon["by_label"] == {"binder_is_target_copy": 161}
    assert health["by_family"]["complexa_beam"]["by_label"] == {
        "binder_is_target_copy": 1, "exit_status=nonzero_exit": 1}
    assert health["totals"]["by_label"]["binder_is_target_copy"] == 162
    # The denominator is stated, never left to be assumed (explicit statistics-scope convention).
    assert "admitted_finals + invalid_finals" in health["denominator"]
    assert "whole-archive" in health["scope"]


def test_fixa_the_breakdown_is_constant_size_in_the_number_of_rows():
    """A per-family count per label -- never a row list -- so it cannot grow with the run."""
    from trex.execution.tranches import TrancheLedger
    def health(n):
        ledger = object.__new__(TrancheLedger)
        ledger.read = lambda: {"batches": {"b": {
            "method_family": "complexa_best_of_n", "final_rows": [],
            "invalid_finals": {str(i): {"reason": "binder_is_target_copy"} for i in range(n)}}}}
        return ledger.invalid_final_health()
    small, large = health(5), health(5000)
    # A thousandfold more invalid finals may only widen the printed integers, and no
    # per-row identity may appear at all.
    assert len(repr(large)) - len(repr(small)) <= 4 * (len("5000") - len("5"))
    assert "4999" not in repr(large) and "'0'" not in repr(large)


def test_fixa_the_new_block_is_declared_classified_and_kept_in_the_core():
    from trex.decision_context import KEEP_BINS
    from trex.llm.context_packing import _core_evidence
    from trex.llm.retention_policy import classify
    assert "binder_is_target_copy" in KEEP_BINS
    row = classify("evidence.invalid_final_health")
    assert row is not None and row.disposition == "keep"
    out = {"evidence": {"invalid_final_health": {"by_family": {"f": {"invalid_finals": 3}}},
                        "execution_realization": {"by_family": {}}, "axis_stats": {}, "examples": [1, 2, 3],
                        "presentation": {"full_summary_ref": "r"}}}
    _core_evidence(out)
    assert out["evidence"]["invalid_final_health"]["by_family"]["f"]["invalid_finals"] == 3
    assert "examples" not in out["evidence"]


def test_fixa_both_roles_are_told_what_the_block_means(monkeypatch):
    """In the campaign system prompt only: the public planner system prompt is byte-frozen."""
    from trex import campaign_contract
    for profile in ("structural_campaign", "target_frame_campaign"):
        monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
        for role in ("planner", "supervisor"):
            prompt = campaign_contract.system_prompt(role)
            assert "invalid_final_health" in prompt
            assert "invalid_share" in prompt
            # The denominator must be stated, never left to be assumed.
            assert "admitted_finals + invalid_finals" in prompt
            # A refused final must not read as negative evidence about admitted designs.
            assert "not a failed protein" in prompt
