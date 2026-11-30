"""Pinned official MSA reuse does not change native optimization or binder input."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from trex.native.arcrefine_msa import cached_chain_yaml, checked_msas, main


def pin(tmp_path, sequence="ACDE"):
    csv = tmp_path / "target msa.csv"
    csv.write_text("key,sequence\n-1," + sequence + "\n-1,AC-E\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"generator": "boltz.main.compute_msa", "pairing_strategy": "greedy",
        "msas": [{"sequence": sequence, "path": csv.name, "sha256": hashlib.sha256(csv.read_bytes()).hexdigest()}]}))
    config = tmp_path / "official.json"
    config.write_text(json.dumps({"targets": [{"sequence": sequence, "use_msa": True}] * 3,
        "seed": 51, "phase_steps": [100, 100, 10]}))
    return manifest, hashlib.sha256(manifest.read_bytes()).hexdigest(), config, csv


def test_target_path_only_and_binder_empty(tmp_path):
    manifest, sha, config, csv = pin(tmp_path)
    msas = checked_msas(manifest, sha, config)
    def original(name, chain):
        return f"  - protein:\n        id: [{name}]\n        sequence: {chain.sequence}" + (
            "" if chain.use_msa else "\n        msa: empty")
    wrapped = cached_chain_yaml(original, msas)
    target = SimpleNamespace(sequence="ACDE", use_msa=True)
    # Target-only, parent prediction and final fresh prediction reuse this function;
    # their physical chain names need not match.
    for chain in ("A", "B", "D"):
        assert wrapped(chain, target) == original(chain, target) + "\n        msa: " + json.dumps(str(csv))
    binder = SimpleNamespace(sequence="ACDE", use_msa=False)
    assert wrapped("A", binder) == original("A", binder)
    with pytest.raises(ValueError, match="No pinned"):
        wrapped("A", SimpleNamespace(sequence="AAAA", use_msa=True))


@pytest.mark.parametrize("change", ["manifest", "csv", "query", "entity_set"])
def test_mismatch_does_not_fall_back_to_server(tmp_path, change):
    manifest, sha, config, csv = pin(tmp_path)
    if change == "manifest":
        manifest.write_text(manifest.read_text() + " ")
    elif change == "csv":
        csv.write_text(csv.read_text().replace("AC-E", "ACDE"))
    elif change == "query":
        row = json.loads(manifest.read_text())
        row["msas"][0]["sequence"] = "AAAA"
        manifest.write_text(json.dumps(row))
        sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    else:
        config.write_text(json.dumps({"targets": [{"sequence": "AAAA", "use_msa": True}]}))
    with pytest.raises(ValueError):
        checked_msas(manifest, sha, config)


def test_native_validate_arguments_unchanged(tmp_path, monkeypatch):
    import sys
    import trex.native.arcrefine_msa as wrapper
    manifest, sha, config, _ = pin(tmp_path)
    before = config.read_bytes()
    calls = []
    monkeypatch.setattr(wrapper.runpy, "run_module", lambda mod, **kw: calls.append((mod, list(sys.argv), kw)))
    monkeypatch.setattr(sys, "argv", ["arcrefine-pinned-python"])
    main(["--manifest", str(manifest), "--manifest-sha256", sha, "--", "-m",
          "structural_carryover.cli", str(config), "--validate-only", "--seed", "12"])
    assert calls == [("structural_carryover.cli", ["structural_carryover.cli", str(config),
                      "--validate-only", "--seed", "12"], {"run_name": "__main__"})]
    assert config.read_bytes() == before
