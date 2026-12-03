"""One AF2-Multimer model per strict judgement under ``canonical_af2_structural_target_aligned``.

T-REX draws the model from an attempt-stable id and the frozen campaign seed; it is never a
launch setting, never shown to the LLMs, and every other evaluation keeps model_1.
"""
import hashlib
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from trex.af2_models import (CANDIDATE_HASH_MODEL_RULE, MODEL_1_RULE, MULTIMER_MODELS, drawn_model,
                             drawn_model_index, evaluator_weight_models, model_rule, scope_protocol)
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_TARGET_PROFILE as NEW
from trex.tests.fixtures.campaign_entry_prepare_and_approve import definition  # noqa: F401


def test_the_draw_is_uniform_stable_and_seeded():
    counts = Counter(drawn_model_index(f"tranche_L_o{i}", 7) for i in range(5000))
    assert set(counts) == set(range(5)) and all(900 < n < 1100 for n in counts.values())
    assert drawn_model("tranche_L_o1", 7) == drawn_model("tranche_L_o1", 7)
    assert [drawn_model_index(f"x{i}", 7) for i in range(50)] != [drawn_model_index(f"x{i}", 8) for i in range(50)]
    material = "tranche_L_o1|af2_model|s7".encode()
    assert drawn_model_index("tranche_L_o1", 7) == int(hashlib.sha256(material).hexdigest(), 16) % 5
    for seed in (None, -1, 1.0, True):
        with pytest.raises(ValueError, match="campaign seed"):
            drawn_model_index("x", seed)


def test_only_the_structural_target_aligned_profile_draws():
    assert model_rule(NEW) == CANDIDATE_HASH_MODEL_RULE
    for other in (STRUCTURAL_BINDER_PROFILE, "canonical_af2_target_aligned", "native_af2", None):
        assert model_rule(other) == MODEL_1_RULE
        assert evaluator_weight_models(other, ["model_1_multimer_v3"]) == ["model_1_multimer_v3"]
    assert evaluator_weight_models(NEW, ["model_3_multimer_v3"]) == list(MULTIMER_MODELS)


def test_canonical_L_draws_from_its_attempt_stable_id():
    from trex.backends.af2 import _canonical_model, canonical_l_model
    model = canonical_l_model("o9", 3)
    assert model == drawn_model("tranche_L_o9", 3)
    assert _canonical_model(NEW, "tranche_L_o9_a1", 3) == _canonical_model(NEW, "tranche_L_o9_a4", 3) == model
    assert _canonical_model(STRUCTURAL_BINDER_PROFILE, "tranche_L_o9_a1", 3) is None
    assert _canonical_model(NEW, "observation_af2_x", 3) is None  # not a canonical L
    with pytest.raises(ValueError, match="attempt-stable"):
        _canonical_model(NEW, "tranche_L_o9", 3)


def test_one_scope_and_one_evaluator_identity_hold_every_model():
    from trex.af2_protocol import protocol_hash, refilter_protocol
    from trex.observations.evaluation import evaluator_profile
    protocols = [refilter_protocol("af2_refold", model_names=[m], num_recycles=3, use_initial_guess=True)
                 for m in MULTIMER_MODELS]
    assert len({protocol_hash(scope_protocol(p, NEW)) for p in protocols}) == 1
    assert len({protocol_hash(scope_protocol(p, STRUCTURAL_BINDER_PROFILE)) for p in protocols}) == 5
    provenance = {"source_files": {}, "runner_files": {}, "weights": {}}

    def identity(protocol, profile):
        return evaluator_profile({"evaluator_provenance": provenance, "scoring_protocol": protocol,
                                  "observation_profile": profile})
    assert len({json.dumps(identity(p, NEW), sort_keys=True) for p in protocols}) == 1
    assert len({json.dumps(identity(p, "canonical_af2_target_aligned"), sort_keys=True) for p in protocols}) == 5


def test_a_report_must_run_its_expected_model():
    from trex.af2_protocol import refilter_protocol
    from trex.execution.tranche_controller import TrancheController
    from trex.observations.evaluation import evaluator_profile
    report = {"evaluator_provenance": {"source_files": {}, "runner_files": {}, "weights": {}},
              "scoring_protocol": refilter_protocol("af2_refold", model_names=["model_4_multimer_v3"],
                                                    num_recycles=3, use_initial_guess=True),
              "observation_profile": NEW, "execution_input": {"seed": 5}}
    me = SimpleNamespace(evaluator=evaluator_profile(report), observation_profile=NEW)
    TrancheController._verify_evaluator(me, report, expected_seed=5, expected_model="model_4_multimer_v3")
    with pytest.raises(ValueError, match="advisory prediction protocol"):
        TrancheController._verify_evaluator(me, report, expected_seed=5, expected_model="model_2_multimer_v3")


def _beam(monkeypatch, profile, config_delta=None, candidate_id="cx"):
    from pathlib import Path
    from trex.backends.complexa import build_complexa_overrides
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", profile)
    return build_complexa_overrides(config_delta=config_delta or {}, family="complexa_beam",
                                    candidate_id=candidate_id, target_id="T", run_name="r",
                                    repo=Path("/opt/complexa"), campaign_seed=4)


def test_a_complexa_launch_runs_its_drawn_model_and_names_none(monkeypatch):
    prefix = "++generation.reward_model.reward_models.af2folding.model_nums="
    drawn = [next(o for o in _beam(monkeypatch, NEW, candidate_id=f"c{i}") if o.startswith(prefix))
             for i in range(40)]
    assert drawn == [f"{prefix}{drawn_model_index(f'c{i}', 4)}" for i in range(40)]
    assert len(set(drawn)) == 5  # one scalar index per launch; ColabDesign wraps it in a list
    assert f"{prefix}0" in _beam(monkeypatch, STRUCTURAL_BINDER_PROFILE)
    with pytest.raises(ValueError, match="reward_af2_model_nums is set by T-REX"):
        _beam(monkeypatch, NEW, {"reward_af2_model_nums": "0"})


def test_the_model_is_neither_a_planner_parameter_nor_a_prompt_field():
    from trex.decision_context import KEEP_BINS, MODERN_KEEP_BINS, compact_row
    from trex.methods import official_defaults as od
    for family in ("complexa_beam", "complexa_mcts", "complexa_fk_steering", "complexa_best_of_n"):
        assert "reward_af2_model_nums" not in od.parameters(family)
        assert "reward_af2_model_nums" not in (od.view(family) or {})
        assert "reward_af2_model_nums" in od.fixed_by_trex(family)
    assert not {key for key in KEEP_BINS | MODERN_KEEP_BINS if key.startswith("af2_model")}
    bins = {"evaluation_status": "complete", "af2_model_name": "model_3_multimer_v3", "af2_model_source": "receipt",
            "af2_model_mismatch": "1", "af2_model_requested": "model_2_multimer_v3"}
    shown = compact_row({"ref": {}, "bins": bins}, "fixture", MODERN_KEEP_BINS)
    assert "multimer" not in json.dumps(shown) and shown["bins"] == {"evaluation_status": "complete"}


def _receipt(progress, scored_path, pdb, model, *, stamp, candidate_id="cand"):
    from trex.af2_protocol import progress_artifact
    directory = progress_artifact(progress, "af2_protocol_receipts")
    directory.mkdir(parents=True, exist_ok=True)
    from trex.af2_protocol import refilter_protocol
    key = hashlib.sha256(str(scored_path).encode()).hexdigest()
    (directory / (key + ".json")).write_text(json.dumps({
        "candidate_id": candidate_id, "pdb_path": str(scored_path), "timestamp": stamp,
        "pdb_sha256": hashlib.sha256(pdb.read_bytes()).hexdigest(), "launch_protocol_id": "launch",
        "backprop": False, "use_initial_atom_pos": False,
        "actual": refilter_protocol("af2_refold", model_names=[model], num_recycles=3, use_initial_guess=True)}))


def _inline_row(tmp_path, monkeypatch, receipt_model):
    from trex.output_parsers.complexa import parse_complexa_output
    from trex.output_parsers.types import ParserContext
    import csv
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", NEW)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    out = tmp_path / "out"
    out.mkdir()
    pdb = out / "s0.pdb"
    pdb.write_text("ATOM\n")
    row = {"sample_type": "final", "af2folding_plddt_log": "0.93", "af2folding_i_pae": "0.1",
           "af2folding_rmsd": "1.0", "af2folding_i_ptm_log": "0.85"}
    with (out / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pdb_path", *row])
        writer.writeheader()
        writer.writerow({"pdb_path": str(pdb), **row})
    ctx = ParserContext(target_id="T", runtime_bucket_id="rb", candidate_id="cand", parent_ids=["cand"],
                        method_family="complexa_beam", tick_id="t1")
    (record,) = parse_complexa_output(out, ctx)
    progress = tmp_path / "progress" / "af2_progress.jsonl"
    progress.parent.mkdir()
    if receipt_model is not None:
        # As Complexa writes it: keyed by the scored temporary copy's path, not the final PDB's.
        _receipt(progress, tmp_path / "tmp" / "temp_sample_0.pdb", pdb, receipt_model, stamp=2.)
    slot = SimpleNamespace(proc=SimpleNamespace(_trex_progress_path=progress, _trex_progress_protocol_id="launch"),
                           cand=SimpleNamespace(candidate_id="cand", config_delta={}), launched_at=0.)
    return record, slot


@pytest.mark.parametrize("receipt", [None, "requested", "other"])
def test_inline_rows_record_the_model_that_ran_and_keep_a_mismatch(tmp_path, monkeypatch, receipt, capsys):
    from trex.af2_protocol import annotate_native_result, complexa_inline_scope, protocol_hash
    requested = drawn_model("cand", 2)
    other = next(m for m in MULTIMER_MODELS if m != requested)
    record, slot = _inline_row(tmp_path, monkeypatch, {None: None, "requested": requested, "other": other}[receipt])
    row = annotate_native_result(slot, record, campaign_seed=2)
    assert row.metrics["pLDDT"] == record.metrics["pLDDT"]  # kept in every case
    assert row.bins["scoring_protocol_status"] == "complexa_inline_launch_pinned"
    assert row.bins["scoring_protocol_sha256"] == protocol_hash(complexa_inline_scope())
    if receipt is None:
        assert (row.bins["af2_model_name"], row.bins["af2_model_source"]) == (requested, "requested")
    elif receipt == "requested":
        assert (row.bins["af2_model_name"], row.bins["af2_model_source"]) == (requested, "receipt")
        assert "af2_model_mismatch" not in row.bins
    else:
        assert (row.bins["af2_model_name"], row.bins["af2_model_source"]) == (other, "receipt")
        assert row.bins["af2_model_mismatch"] == "1" and row.bins["af2_model_requested"] == requested
        assert "WARNING" in capsys.readouterr().out


def test_final_su_counts_strict_rows_by_model_and_mismatches():
    from trex.final_su import _af2_model_counts
    rows = [SimpleNamespace(result_id="a", bins={"af2_model_name": "model_2_multimer_v3"}),
            SimpleNamespace(result_id="b", bins={"af2_model_name": "model_2_multimer_v3", "af2_model_mismatch": "1"}),
            SimpleNamespace(result_id="c", bins={}), SimpleNamespace(result_id="d"),
            SimpleNamespace(result_id="e", bins={"af2_model_name": "model_5_multimer_v3", "af2_model_mismatch": "1"})]
    assert _af2_model_counts(rows, {"a", "b", "c"}) == {
        "strict_rows_by_af2_model": {"model_2_multimer_v3": 2, "unrecorded": 1}, "af2_model_mismatch_rows": 2}


def test_resident_model_holds_all_five_multimer_models_under_the_drawing_profile(monkeypatch):
    import sys
    from trex import af2_resident_worker as worker
    built = []

    class Fake:
        def __init__(self, **spec):
            built.append(spec)
            self._model_names = spec["model_names"]

        def prep_inputs(self, *a, **k):
            pass
    monkeypatch.setitem(sys.modules, "colabdesign.af.prep", SimpleNamespace(prep_pdb=None))
    monkeypatch.setattr(worker, "input_lengths", lambda prep, *request: (88, 60))
    monkeypatch.setattr(worker, "fresh_subbatch_size", lambda *key: None)
    models = worker.ResidentModels()
    models.constructor = Fake
    spec = {"use_multimer": True, "model_names": ["model_3_multimer_v3"]}
    models.begin("in.pdb", "A", "B", load_all_multimer=True)
    first = models.make(**spec)
    models.begin("in.pdb", "A", "B", load_all_multimer=True)
    assert models.make(**{**spec, "model_names": ["model_5_multimer_v3"]}) is first  # no rebuild on a model change
    assert built == [{**spec, "model_names": list(MULTIMER_MODELS)}]
    models.begin("in.pdb", "A", "B", load_all_multimer=True)
    with pytest.raises(RuntimeError, match="non-multimer"):
        models.make(**{**spec, "model_names": ["model_1_ptm"]})
    models.begin("in.pdb", "A", "B")  # every other profile: the named model only
    models.make(**{**spec, "model_names": ["model_1_multimer_v3"]})
    assert built[-1]["model_names"] == ["model_1_multimer_v3"]


def test_the_registry_carries_the_model_preflights_to_certification(tmp_path, definition):
    from trex import campaign_entry as ce
    from trex.tests.fixtures.campaign_entry_prepare_and_approve import _registry, _write
    assert definition.campaign.execution.canonical_observation_profile == NEW
    report = _write(tmp_path / "model_1.json", {"fixture": 1})
    models = {f"model_{k}_multimer_v3": _write(tmp_path / f"model_{k}.json", {"fixture": k}) for k in range(2, 6)}
    loaded = ce.load_registry(_registry(tmp_path, definition, evaluator={"preflight_report": report,
                                                                        "model_reports": models}), definition)
    assert loaded["evaluator"] == {**report, "model_reports": models}
    with pytest.raises(ce.PrepareError, match="evaluator.model_reports"):
        ce.load_registry(_registry(tmp_path, definition, evaluator={"preflight_report": report,
                                                                    "model_reports": [report]}), definition)


def test_the_receipt_is_found_by_content_latest_first_and_indexed_once_per_launch(tmp_path, monkeypatch):
    from trex import af2_protocol
    from trex.af2_protocol import annotate_native_result
    requested = drawn_model("cand", 2)
    other = next(m for m in MULTIMER_MODELS if m != requested)
    record, slot = _inline_row(tmp_path, monkeypatch, None)
    pdb = tmp_path / "out" / "s0.pdb"
    progress = slot.proc._trex_progress_path
    _receipt(progress, tmp_path / "tmp" / "a.pdb", pdb, other, stamp=1.)       # pre-refinement score
    _receipt(progress, tmp_path / "tmp" / "b.pdb", pdb, requested, stamp=3.)   # final score, same bytes
    _receipt(progress, tmp_path / "tmp" / "c.pdb", pdb, other, stamp=9., candidate_id="another")
    reads = []
    original = af2_protocol.json.loads
    monkeypatch.setattr(af2_protocol.json, "loads", lambda text, *a, **k: reads.append(1) or original(text, *a, **k))
    first = annotate_native_result(slot, record, campaign_seed=2)
    second = annotate_native_result(slot, record, campaign_seed=2)
    for row in (first, second):
        assert (row.bins["af2_model_name"], row.bins["af2_model_source"]) == (requested, "receipt")
        assert "af2_model_mismatch" not in row.bins
    assert len(reads) == 3  # three receipts, read once for both rows
    # Another candidate's receipt for the same bytes is not this launch's evidence.
    (tmp_path / "progress2").mkdir()
    lone = tmp_path / "progress2" / "af2_progress.jsonl"
    _receipt(lone, tmp_path / "tmp" / "d.pdb", pdb, other, stamp=5., candidate_id="another")
    row = annotate_native_result(SimpleNamespace(proc=SimpleNamespace(_trex_progress_path=lone), cand=slot.cand,
                                                 launched_at=0.), record, campaign_seed=2)
    assert row.bins["af2_model_source"] == "requested"



@pytest.mark.native_library  # annotate_native_result's receipt verification of native final scores (native_af2 only)
def test_a_native_receipt_of_the_scored_temporary_copy_verifies_the_final_structure(tmp_path, monkeypatch):
    from dataclasses import replace
    from trex.af2_protocol import annotate_native_result, refilter_protocol
    from trex.tests.fixtures.controller_integration_failure_reproductions import record, slot_at
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "native_af2")
    slot = slot_at(tmp_path)
    slot.proc = SimpleNamespace(_trex_progress_path=tmp_path / "trex_progress.jsonl", _trex_progress_protocol_id="launch")
    final = tmp_path / "final.pdb"
    final.write_text("final structure")
    temporary = tmp_path / "tmp" / "temp_sample_0.pdb"  # Complexa scores a copy with the same bytes
    result = replace(record(slot), metrics={"pLDDT": 95, "iPAE": .1, "binder_scRMSD": 1},
                     artifacts={"pdb_path": str(final)})
    directory = tmp_path / "af2_protocol_receipts"
    directory.mkdir()
    receipt = {"candidate_id": slot.cand.candidate_id, "launch_protocol_id": "launch", "timestamp": 110,
               "pdb_path": str(temporary), "backprop": False, "use_initial_atom_pos": False,
               "actual": refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3,
                                           use_initial_guess=True),
               "pdb_sha256": hashlib.sha256(final.read_bytes()).hexdigest()}
    path = directory / (hashlib.sha256(str(temporary).encode()).hexdigest() + ".json")
    path.write_text(json.dumps(receipt))
    verified = annotate_native_result(slot, result)
    assert verified.bins["scoring_protocol_status"] == "verified" and verified.metrics["pLDDT"] == 95
    assert verified.artifacts["af2_protocol_receipt"] == str(path)
    # Its other checks still hold: the receipt of another launch does not verify.
    slot.proc = SimpleNamespace(_trex_progress_path=tmp_path / "trex_progress.jsonl", _trex_progress_protocol_id="other")
    assert "pLDDT" not in annotate_native_result(slot, result).metrics
