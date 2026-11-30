"""Target-copy predicate shared by native output parsing and canonical admission."""
from __future__ import annotations


#: A generated binder shorter than this is never called a target copy.
#: An exact run of 12 residues occurs by chance with probability ~20**-12 (~1e-16), so
#: this excludes nothing real; it exists so a pathologically short design can never be
#: disqualified by coincidence.
TARGET_COPY_MIN_LENGTH = 12


def target_copy_chain(binder_sequence, target_sequences) -> str | None:
    """The target chain a generated binder verbatim reproduces, or ``None``.

    In a novelty sweep over 326 distinct binder sequences from earlier campaigns on a
    homotrimer target, **26 (8.0%)** were a literal substring of the target chain in their
    own AF2 prediction (25 `complexa_best_of_n`, 1 `complexa_beam`). All 26 sit at the lowest
    novelty level. They are disqualified by construction: a binder that *is* the target is not
    a binder.

    The test is containment, not equality, and that is load-bearing: **none** of the 26
    is a whole-chain copy. They are proper substrings, 55-120 residues of the 152-residue
    chain, so an equality test would catch zero of them.

    ``target_sequences`` maps chain ID to the one-letter sequence of the frozen,
    hash-validated target.
    """
    sequence = str(binder_sequence or "").strip().upper()
    if len(sequence) < TARGET_COPY_MIN_LENGTH:
        return None
    for chain in sorted(target_sequences or {}):
        if sequence in str(target_sequences[chain] or "").strip().upper():
            return chain
    return None
