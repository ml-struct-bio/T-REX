"""A target-copy admission guard and a TMPDIR length preflight.

* A binder whose sequence is a literal substring of a target chain is rejected at
  admission (``target_copy_chain``). A novelty sweep over the 326 distinct binder sequences
  of four recorded campaigns on a homotrimer target found 26 (8.0%) such copies: 25
  `complexa_best_of_n`, 1 `complexa_beam`; all at the lowest novelty level, pLDDT 51.7-74.7,
  none strict.
* ``TMPDIR`` is length-checked at prepare and in the launch prelude, because a path too
  long for the ``torch_shm_manager`` socket (``sun_path``) hangs the GPU worker.
"""
from __future__ import annotations

import pathlib

import pytest

from trex.campaign_entry import (SUN_PATH_MAX_BYTES, TMPDIR_MAX_LENGTH,
                                    TORCH_SHM_SUFFIX_BYTES, _run_environment_lines,
                                    tmpdir_too_long)
from trex.execution.tranche_controller import (TARGET_COPY_MIN_LENGTH,
                                               _one_letter_chain_sequences,
                                               final_mismatch_label, target_copy_chain)

# A synthetic 152-residue chain (fixed literal) standing in for one protomer of a homotrimer.
TRIMER_CHAIN_A = ("VLRTRAVTASGMKVWQGNNRGVENCIYNQGQWYGWGEFYRTPVHGLPGKDRELYDWPWLEQQQRYIAWELSHVYPR"
                  "FSNARGGWIYYLTILGSFSPYLCFDAHMRQFFMSKYVNDCCLDWQPFFFTFMNYGCEMQRMADATWNFKGHQDMVD")
TARGET = {"A": TRIMER_CHAIN_A, "B": TRIMER_CHAIN_A, "C": TRIMER_CHAIN_A}

#: The live sweep's data directory. Absent on a checkout without the results tree, in
#: which case the replay test skips rather than silently passing.
# --------------------------------------------------------------------------- target-copy guard

def test_a_verbatim_substring_of_a_target_chain_is_caught():
    assert target_copy_chain(TRIMER_CHAIN_A[20:100], TARGET) == "A"


def test_containment_not_equality_is_what_matters():
    """None of the 26 live hits is a whole-chain copy -- they are 55-120 residues of a
    152-residue chain -- so an equality test would have caught zero of them."""
    assert target_copy_chain(TRIMER_CHAIN_A, TARGET) == "A"            # equality still caught
    assert target_copy_chain(TRIMER_CHAIN_A[:55], TARGET) == "A"       # and a proper substring
    assert len(TRIMER_CHAIN_A) == 152


def test_a_genuine_binder_is_not_caught():
    """A designed sequence that is not a run of the target passes, including one that
    shares a long stretch but differs by a single residue."""
    assert target_copy_chain("MKQLEDKVEELLSKNYHLENEVARLKKLVGER", TARGET) is None
    nearly = TRIMER_CHAIN_A[20:100]
    mutated = nearly[:40] + ("W" if nearly[40] != "W" else "G") + nearly[41:]
    assert target_copy_chain(mutated, TARGET) is None


def test_a_short_sequence_is_never_called_a_target_copy():
    """The floor exists so a pathologically short design cannot be disqualified by a
    chance match; it excludes nothing real (the live pool's shortest binder is 50)."""
    short = TRIMER_CHAIN_A[:TARGET_COPY_MIN_LENGTH - 1]
    assert target_copy_chain(short, TARGET) is None
    assert target_copy_chain(TRIMER_CHAIN_A[:TARGET_COPY_MIN_LENGTH], TARGET) == "A"


@pytest.mark.parametrize("value", ["", None, "   "])
def test_an_empty_sequence_is_not_a_target_copy(value):
    assert target_copy_chain(value, TARGET) is None


def test_it_names_the_chain_and_is_deterministic():
    chains = {"B": "AAAA" + TRIMER_CHAIN_A[:40] + "AAAA", "C": TRIMER_CHAIN_A}
    assert target_copy_chain(TRIMER_CHAIN_A[:40], chains) == "B"  # sorted order, not dict order


def test_the_rejection_gets_its_own_typed_label():
    """`observe_generation` turns the ValueError into a typed `reject_invalid_final`
    receipt; the label must not be confused with the target-chain mismatches."""
    exc = ValueError("binder reproduces target chain A verbatim (80 of 152 residues)")
    assert final_mismatch_label(pathlib.Path("/nonexistent.pdb"), pathlib.Path("/nope.pdb"),
                                ("A",), exc) == "binder_is_target_copy"
    other = ValueError("Native sequence differs from saved binder structure")
    assert final_mismatch_label(pathlib.Path("/nonexistent.pdb"), pathlib.Path("/nope.pdb"),
                                ("A",), other) == "binder_sequence_mismatch"


def test_one_letter_sequences_come_from_the_frozen_residue_mapping():
    mapping = [{"pdb": ["A", 1, "", "ARG"]}, {"pdb": ["A", 2, "", "THR"]},
               {"pdb": ["B", 1, "", "PRO"]}]
    assert _one_letter_chain_sequences(mapping) == {"A": "RT", "B": "P"}
    assert _one_letter_chain_sequences([]) == {}


def test_the_guard_runs_at_admission_before_the_canonical_L_reservation():
    """Placement is the point: catching this at result processing would already have
    paid the AF2 spend. `_row` raises and `observe_generation` records it."""
    import inspect
    from trex.execution import tranche_controller as tc
    row = inspect.getsource(tc.TrancheController._row)
    assert "target_copy_chain(actual_sequence, self.target_chain_sequences)" in row
    observe = inspect.getsource(tc.TrancheController.observe_generation)
    # The typed receipt path the raise lands in, so nothing is silently dropped.
    assert "reject_invalid_final" in observe and "final_mismatch_label" in observe


def test_the_target_sequences_come_from_the_validated_frozen_profile():
    """Measured against the hash-validated mapping, not a re-read of the target file."""
    import inspect
    from trex.execution import tranche_controller as tc
    init = inspect.getsource(tc.TrancheController.__init__)
    assigned = init.index("self.target_chain_sequences = _one_letter_chain_sequences(")
    assert assigned > init.index('self.target_profile["mapping_sha256"] != digest(')
    assert assigned > init.index('self.target_profile["sequence_sha256"] != digest(selected)')


# --------------------------------------------------------------------------- TMPDIR length

def test_the_bound_is_derived_from_its_two_measured_components():
    """73 characters pass and 74 fail: ``sun_path`` (107 bytes) minus the torch shm socket
    suffix (34). Both terms are exactly known, so no margin is taken: a guessed margin would
    refuse run roots that demonstrably work."""
    assert SUN_PATH_MAX_BYTES == 107
    assert TORCH_SHM_SUFFIX_BYTES == len("/torch-shm-dir-") + 6 + len("/manager.sock") == 34
    assert TMPDIR_MAX_LENGTH == SUN_PATH_MAX_BYTES - TORCH_SHM_SUFFIX_BYTES == 73


def test_the_measured_threshold_is_the_boundary():
    assert tmpdir_too_long("/" + "x" * 72) is None      # 73 characters: PASS
    assert tmpdir_too_long("/" + "x" * 73) is not None  # 74 characters: FAIL


def test_the_message_names_the_real_cause_not_the_method():
    reason = tmpdir_too_long("/" + "x" * 120)
    for token in ("TMPDIR", "sun_path", "torch_shm_manager", "24 h hard ceiling", "121", "73"):
        assert token in reason
    # "check len(TMPDIR) before blaming a method": the message must not read as a
    # PXDesign defect, and must say what to do.
    assert "installation profile" in reason


def test_an_absent_or_short_tmpdir_is_accepted():
    for value in (None, "", "/tmp", "/scratch/x/tmp"):
        assert tmpdir_too_long(value) is None


def test_the_live_campaign_tmpdir_would_have_been_refused():
    """`$RUN/tmp` of a long campaign run root exceeds the bound and is refused."""
    run = ("/example/storage/long/campaign/worktree/binder_runs/trgt/campaign_runs_dir"
           "/trgt_lower_example_run_01/tmp")
    assert len(run) > TMPDIR_MAX_LENGTH
    assert tmpdir_too_long(run) is not None


def test_the_bound_separates_the_hung_campaigns_from_the_fixed_ones():
    """Calibration on recorded installation profiles.

    Runs that set no TMPDIR use `$RUN/tmp` at 104 characters and hung; runs with
    `TMPDIR=/data/trex/reference/trex_tmp` (29) did not. The guard refuses exactly
    the first pair and accepts exactly the second.
    """
    campaigns = "/example/storage/long/campaign/worktree/binder_runs/trgt/campaign_runs_dir"
    for run in ("trgt_lower_example_run_01", "trgt_upper_example_run_02"):
        default = f"{campaigns}/{run}/tmp"
        assert len(default) == 104
        assert tmpdir_too_long(default) is not None
    assert tmpdir_too_long("/data/trex/reference/trex_tmp") is None


def test_prepare_refuses_before_the_run_root_exists():
    import inspect
    from trex import campaign_entry
    source = inspect.getsource(campaign_entry.prepare)
    guard = source.index("tmpdir_too_long")
    assert guard < source.index("run.mkdir(")
    # The effective value: the installation profile's override, else $RUN/tmp.
    assert 'installation_env.get("TMPDIR")' in source


def test_the_launch_prelude_checks_the_effective_value_after_sourcing():
    lines = _run_environment_lines(pathlib.Path("/run"), "/usr/bin/python3")
    sourced = next(i for i, line in enumerate(lines) if 'source "$RUN/runtime.env"' in line)
    guard = next(i for i, line in enumerate(lines) if "${#TMPDIR}" in line)
    # The installation profile may override TMPDIR, so the guard must come after it.
    assert guard > sourced
    text = lines[guard]
    assert f"-le {TMPDIR_MAX_LENGTH}" in text and "[FATAL]" in text and "exit 4" in text
    assert "24 h ceiling" in text
