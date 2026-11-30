"""An LLM-proposed structure_refilter is tagged parent_model_refold ONLY when it
materially changes the canonical AF2 scoring config; a no-op/default re-score is
canonical (off-budget, SU credited to the upstream generator)."""
from __future__ import annotations
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION, PARENT_MODEL_REFOLD
