"""Fixtures and helpers that ``test_proton_admission.py`` shares with other test modules."""

import time
from trex.identity import digest
from trex.proton.contracts import paired_arms, arm_key
from trex.tests.fixtures.sequence_tranches import make_ledger


COMMON = {"campaign_denovo": True, "sequence_mapping_valid": True, "target_unchanged": True,
          "complete_L": True, "same_L_profile": True, "files_verified": True,
          "geometry_status": "reviewed", "known_control": False}


METRICS = {"pLDDT": 85., "ipTM": .82, "scRMSD": 2., "iPAE": .4}


QUAL = {"status": "provisionally_qualified_for_bounded_pilot"}


def ph_ledger(tmp_path, *, lease_overrun_policy=None):
    ledger = make_ledger(tmp_path, lease_overrun_policy=lease_overrun_policy)
    ledger.configure_ph({"gpu_h": 1., "cpu_core_h": 8., "total_cpu_core_h": 16., "max_gpu_fraction": .1}, L_cpu_threads=4)
    return ledger


def paired_launch(ledger, name="ph", group=None, **overrides):
    group = group or digest(name)
    # Reservation rechecks the Stage A/B caps, so a contract names its stage identity.
    contract = {"comparison_group_id": group, "design_keys": [arm_key(group, a) for a in paired_arms()],
                "cpu_cap_core_h": .4, "stage": "A", "family": "H", "origin_parent_key": digest(["parent", name])}
    launch = {"candidate_id": name, "native_cap_gpu_h": .1, "lease_expires_at": time.time() + 600,
              "paired_contract": contract, **overrides}
    ledger.reserve_wave(request_id="launch:" + name, launches=[launch])
    return contract
