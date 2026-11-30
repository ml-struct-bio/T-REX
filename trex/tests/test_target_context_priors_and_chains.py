"""Failure boundaries: reviewed task context and multichain targets.

Reviewed priors do not redefine allocation. Assembly declarations validate every
physical target chain.
"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from trex.target_context import declared_chains, environment_for_context, load_context
from trex.target_context import prompt_view as prior_view
from trex.tests.fixtures.trimer_target_context import PROTOMER, trimer_context, trimer_pdb, write_context

SU_PRIMARY_TEXT = ("structurally unique successes per worker-wall GPU-hour", "remains primary", "SU/worker")


# --------------------------------------------------------------------------- #2

@pytest.mark.parametrize("profile", ["structural_campaign"])
def test_campaign_prior_view_drops_su_primary_allocation_with_provenance(tmp_path, monkeypatch, profile):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    path = write_context(tmp_path / "modern.json", trimer_context())
    data, sha = load_context(path)
    view = prior_view(data, sha)
    text = json.dumps(view)
    assert not any(phrase in text for phrase in SU_PRIMARY_TEXT)
    assert "allocation" not in view["objectives"] and view["sha256"] == sha
    removed = {item["path"]: item for item in view["objectives_presentation"]["removed"]}
    allocation = data["objectives"]["allocation"]
    assert removed["objectives.allocation"]["sha256"] == hashlib.sha256(
        json.dumps(allocation, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert "secondary_goals" not in view["objectives"]
    if profile == "structural_campaign":
        # Nested SU-primacy text is removed by path; other constraints are kept.
        assert "objectives.constraints[1]" in removed
        assert view["objectives"]["constraints"] == ["Retain all three physical target chains."]


# ------------------------------------------------------------- multichain context

def _resolved(tmp_path, pdb, chains):
    constraint = tmp_path / "target.json"
    constraint.write_text(json.dumps({"target_id": "modern", "target_class": "protein", "chain_ids": chains}))
    return SimpleNamespace(config_path=constraint, pdb_path=pdb, target_id="modern")


def test_homotrimer_context_validates_every_target_chain(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    path = write_context(tmp_path / "modern.json", trimer_context())
    pdb = trimer_pdb(tmp_path / "trimer.pdb")
    env = environment_for_context(path, _resolved(tmp_path, pdb, ["A", "B", "C"]))
    assert env["TREX_TARGET_CONTEXT_SHA256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    data, sha = load_context(path)
    target = prior_view(data, sha)["target"]
    assert target["chain_count"] == 3 and target["chain_lengths"] == {"A": 3, "B": 3, "C": 3}
    assert target["total_length"] == 9 and "sequence" not in target
    assert PROTOMER not in json.dumps(prior_view(data, sha))


def test_homotrimer_context_rejects_chain_count_and_single_chain_mismatch(tmp_path):
    path = write_context(tmp_path / "modern.json", trimer_context())
    pdb = trimer_pdb(tmp_path / "trimer.pdb")
    with pytest.raises(ValueError, match="chain set differs"):
        environment_for_context(path, _resolved(tmp_path, pdb, ["A", "B"]))
    with pytest.raises(ValueError, match="chain set differs"):
        environment_for_context(path, _resolved(tmp_path, pdb, ["A", "C", "B"]))
    mutated = trimer_pdb(tmp_path / "mutated.pdb", mutate_chain="C")
    with pytest.raises(ValueError, match="target chain C"):
        environment_for_context(path, _resolved(tmp_path, mutated, ["A", "B", "C"]))
    # A single-chain context cannot silently validate only the first protomer.
    single = write_context(tmp_path / "single.json", {**trimer_context(), "target": {
        k: v for k, v in trimer_context()["target"].items() if k not in {"chain_ids", "copies"}}})
    with pytest.raises(ValueError, match="one explicitly identified target chain"):
        environment_for_context(single, _resolved(tmp_path, pdb, ["A", "B", "C"]))


@pytest.mark.parametrize("override,message", [
    ({"copies": 2}, "copies must equal"),
    ({"chain_ids": ["A", "A", "B"]}, "unique physical chain_ids"),
    ({"chain_ids": ["A"], "copies": 1}, "at least two"),
    ({"copies": True}, "copies must equal"),
])
def test_invalid_assembly_declarations_fail_closed(tmp_path, override, message):
    path = write_context(tmp_path / "modern.json", trimer_context(**override))
    with pytest.raises(ValueError, match=message):
        load_context(path)


def test_explicit_chain_sequences_need_exact_reference_chain(tmp_path):
    other = "AGS"
    entries = [{"chain_id": c, "sequence": s, "sequence_sha256": hashlib.sha256(s.encode()).hexdigest()}
               for c, s in (("A", PROTOMER), ("B", PROTOMER), ("C", other))]
    data = trimer_context()
    data["target"] = {k: v for k, v in data["target"].items() if k != "copies"}
    data["target"]["chain_sequences"] = entries
    path = write_context(tmp_path / "explicit.json", data)
    assert declared_chains(load_context(path)[0]["target"])[2] == ("C", other)
    pdb = trimer_pdb(tmp_path / "trimer.pdb")
    with pytest.raises(ValueError, match="target chain C"):
        environment_for_context(path, _resolved(tmp_path, pdb, ["A", "B", "C"]))
    data["target"]["reference_chain"] = "C"
    with pytest.raises(ValueError, match="reference chain"):
        load_context(write_context(tmp_path / "bad_ref.json", data))
