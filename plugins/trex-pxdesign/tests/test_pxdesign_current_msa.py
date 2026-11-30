"""Current sequence-keyed MSA inputs reach every PXDesign preparation boundary."""
from copy import deepcopy

import pytest

from trex.methods.catalog import import_plugin

msa = import_plugin("trex_pxdesign.msa")
adapter = import_plugin("trex_pxdesign.adapter")


def _runtime(root, mode="query_only_fallback"):
    sequence = "AGC"
    root.mkdir(exist_ok=True)
    for name in ("pairing.a3m", "non_pairing.a3m"):
        text = ">query\n" + sequence + "\n"
        if mode == "searched":
            text += ">homolog\nAGD\n"
        (root / name).write_text(text)
    return {"target_msas": {msa.sequence_key(sequence): {
        "sequence": sequence, "msa_dir": str(root), "msa_mode": mode}}}


@pytest.mark.parametrize("mode", ["searched", "query_only_fallback"])
def test_current_record_choice_reaches_same_keyed_provenance_and_protocol(tmp_path, mode):
    runtime = _runtime(tmp_path / "msa", mode)
    frozen = deepcopy(runtime)
    records = msa.msa_records(runtime)
    key, record = next(iter(records.items()))
    provenance = msa.msa_provenance(runtime)
    assert provenance == {"target_msas": {key: msa.alignment_provenance(record)}}
    assert adapter.protocol(runtime)["target_msas"] == provenance["target_msas"]
    assert provenance["target_msas"][key]["msa_mode"] == mode
    assert set(provenance["target_msas"][key]["msa_files_sha256"]) == {
        "pairing.a3m", "non_pairing.a3m"}
    assert "msa_query_sha256" not in adapter.protocol(runtime)
    assert runtime == frozen


def _consumer(name):
    return adapter.protocol if name == "protocol" else getattr(msa, name)


@pytest.mark.parametrize("consumer", ["msa_records", "msa_provenance", "protocol"])
@pytest.mark.parametrize("root_key", ["target_sequence", "msa_dir", "msa_mode"])
def test_root_shared_msa_keys_are_rejected_even_with_current_records(tmp_path, consumer, root_key):
    runtime = _runtime(tmp_path / "msa")
    runtime[root_key] = None  # Presence is rejected; null does not hide a root-level input.
    with pytest.raises(ValueError, match="rejects root-level"):
        _consumer(consumer)(runtime)


@pytest.mark.parametrize("consumer", ["msa_records", "msa_provenance", "protocol"])
def test_old_shared_runtime_is_rejected_without_inference(tmp_path, consumer):
    record = next(iter(_runtime(tmp_path / "msa")["target_msas"].values()))
    runtime = {"target_sequence": record["sequence"],
               "msa_dir": record["msa_dir"], "msa_mode": record["msa_mode"]}
    with pytest.raises(ValueError, match="rejects root-level"):
        _consumer(consumer)(runtime)


@pytest.mark.parametrize("runtime", [{}, {"target_msas": None}, {"target_msas": {}}, {"target_msas": []}])
def test_nonempty_sequence_keyed_records_are_required(runtime):
    with pytest.raises(ValueError, match="requires target MSA records"):
        msa.msa_records(runtime)
