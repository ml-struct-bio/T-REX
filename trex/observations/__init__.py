"""Advisory observations requested through ``evaluate_more.observation_requests``.

Observations are requested explicitly and never extend a barrier automatically.
Homo-oligomeric target poses can be symmetry-aware (physical target chains + binder export).

Every observation here is *advisory*: it never mints strict/SU credit, never
replaces a canonical primary L and never measures an experimental endpoint.
Experimental fields stay ``unmeasured``. Missing or failed observations stay
missing/incomplete; nothing is promoted to support without a qualified
protocol (and, for R pose categories, a qualified ``r_pose_policy_id``).

Modules (CPU-only unless stated):

``protocols``  frozen protocol specs, qualification receipts, executable view.
``identity``   exact request/evaluation keys (pose, reference, scope, evaluator, seed).
``ledger``     observation records inside the tranche ledger transaction.
``mouse``      mouse initial pose: CA superposition over the authored residue correspondence.
``geometry``   full-target geometry flags and ``trex.full-target-geometry-review.v1`` receipts.
``r_pose``     C3-aware pose diagnostics, opt-in labels, selector categories.
``linkage``    Proton interface-linkage decomposition exposed as an observation.
``backends``   worker adapters (AF2 observation, ESMFold2 multichain R); GPU at run time only.
``ingest``     verified ingestion of worker outputs into receipts and advisory rows.
``evaluation`` evaluator identity and failure classes (shared with canonical L).
"""
from __future__ import annotations

RECEIPT_SCHEMA = "trex.observation-receipt.v1"
EXPERIMENTAL_UNMEASURED = {"human_pH7.4": "unmeasured", "human_pH6.0": "unmeasured",
                           "mouse_pH7.4": "unmeasured", "affinity": "unmeasured"}
