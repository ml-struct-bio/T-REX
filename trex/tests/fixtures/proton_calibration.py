"""Fixtures and helpers that ``test_proton_calibration.py`` shares with other test modules."""

import json
from pathlib import Path
from types import SimpleNamespace
from trex.identity import RecordRef, digest, molecule_key
from trex.proton import calibration as cal
from trex.proton.profiles import FROZEN_SHA256, STRUCTURAL_OFF_PROFILE_ID
from trex.proton.retention import STRUCTURAL_FLOOR


LOW_PH_OFF_SHA = FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID]


PROFILE = {"observation_profile": "canonical_af2_binder_aligned", "evaluator_profile_sha256": digest("eval"),
           "target_profile_sha256": digest("target")}


ORIGIN = "00000000-0000-4000-8000-0000000000a1"


CONTROL_SEQUENCE = "ACDEFGHIKL"


def archive_control(root, *, lam="0.0", seed=0, sequence=CONTROL_SEQUENCE, receipt_changes=None,
                    plan_parent=None, group=None, registration_path=None, origin=ORIGIN):
    """Archived native lambda0 arm + receipt + parent registration + registered plan + paired ledger row.

    With ``registration_path`` the real registered parent and its already
    registered plan (``group``) are used instead of synthetic ones.
    """
    from trex.af2_observation import file_sha256
    from trex.proton.adapter import FAMILY
    from trex.proton.contracts import arm_key
    from trex.schemas import ResultRecord, to_jsonable
    root.mkdir(parents=True, exist_ok=True)
    group = group or digest("g")
    key = arm_key(group, {"lambda": 0.0, "solver_seed": seed})
    if registration_path is None:
        registration = {"registration_id": digest("registration"), "identity": {"molecule_key": digest("parent")},
                        "frozen_parent": {"sha256": digest("pose")}}
        registration_path = root / "registration.json"
        registration_path.write_text(json.dumps(registration))
    else:
        registration = json.loads(Path(registration_path).read_text())
    receipt = {"design_key": key, "comparison_group_id": group, "lambda": 0.0, "solver_seed": seed,
               "status": "complete", "molecule_key": molecule_key(sequence), "canonical_sequence": sequence,
               **(receipt_changes or {})}
    receipt_path = root / f"receipt_{key[:8]}.json"
    receipt_path.write_text(json.dumps(receipt))
    plans = root / "proton_registry" / "plans"
    if not (plans / f"{group}.json").exists() or plan_parent is not None:
        plans.mkdir(parents=True, exist_ok=True)
        (plans / f"{group}.json").write_text(json.dumps({"comparison_group_id": group,
                                                         "parent_id": plan_parent or registration["registration_id"]}))
    native = ResultRecord("native_l0", ["paired"], "target", FAMILY,  {},   0., "ok",
        {"proton_design_key": key, "comparison_group_id": group, "proton_lambda": lam,
         "proton_solver_seed": str(seed), "proton_arm_status": "complete", "binder_sequence": sequence},
        {"proton_receipt": str(receipt_path), "proton_receipt_sha256": file_sha256(receipt_path),
         "parent_registration": str(registration_path),
         "parent_registration_sha256": file_sha256(registration_path)})
    ref = RecordRef(origin, "result", native.result_id, digest(to_jsonable(native))).to_dict()
    batch = {"admission_mode": "paired_block", "paired_group_id": group,
             "final_rows": [{"design_key": key, "source_ref": ref, "molecule_key": molecule_key(sequence),
                             "frozen_input": {"file_sha256": digest("l0")}, "obligation_id": "o_l0"}]}
    return native, batch, key


def resolved(root, **kw):
    native, batch, key = archive_control(root, **kw)
    state = {"revision": 1, "obligations": {}, "batches": {"pb": batch}}
    return cal.resolve_control_arm(root, design_key=key, ledger_state=state, archive_results=[native],
                                   origin=kw.get("origin", ORIGIN))


def obs(seed, *, molecule="parent", pose="pose", **metrics):
    values = {"pLDDT": 85., "ipTM": .82, "scRMSD": 2., "iPAE": .3, **metrics}
    return {"seed": seed, "identity": {"input_sha256": digest(pose), "molecule_key": digest(molecule), **PROFILE},
            "metrics": values, "ref": {"path": f"/{molecule}/{seed}", "sha256": digest([molecule, seed])}}


def control_obs(seed, **metrics):
    value = obs(seed, molecule="lambda0", pose="l0", **metrics)
    value["identity"]["molecule_key"] = molecule_key(CONTROL_SEQUENCE)
    return value


def panel(root):
    sigma = [cal.sigma_eval_entry("p", [obs(s) for s in (0, 1, 2)])]
    delta = [cal.delta_redesign_entry("p", [obs(s) for s in (0, 1, 2)],
                                      [control_obs(s, pLDDT=83. - s) for s in (0, 1, 2)],
                                      control_arm=resolved(root))]
    return sigma, delta


def receipt(root, **overrides):
    sigma, delta = panel(root)
    values = dict(sigma_eval=sigma, delta_redesign=delta, observation_profile="canonical_af2_binder_aligned",
                  evaluator_profile_sha256=digest("eval"), target_profile_sha256=digest("target"),
                  solver_profile_sha256=LOW_PH_OFF_SHA, panel_manifest={"lambda_positive_included": False,
                  "selection": "preregistered original/lambda0 subset"}, cost={"gpu_h": .1})
    values.update(overrides)
    return cal.calibration_receipt(**values)


def write_receipt(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(receipt(tmp_path)))
    return path


def ledger_with(root, lambda_positive_complete: bool):
    """Ledger with the archived lambda0 control block plus one lambda>0 arm of the same group."""
    from trex.proton.contracts import arm_key
    native, batch, _ = archive_control(root)
    key = arm_key(batch["paired_group_id"], {"lambda": 0.3, "solver_seed": 0})
    batch["final_rows"].append({"design_key": key, "obligation_id": "o1", "source_ref": {"local_id": "child"}})
    state = {"revision": 7, "archive_id": ORIGIN,
             "obligations": {"o1": {"status": "complete" if lambda_positive_complete else "queued"}},
             "batches": {"pb": batch}}
    results = [SimpleNamespace(result_id="child", bins={"proton_design_key": key, "proton_lambda": "0.3"}),
               native]
    return state, results


def file_ledger(root, state):
    """The archive's ledger file (tau_status reads the freeze binding from it)."""
    from trex.tests.fixtures.ledger_shim import DictLedger
    path = Path(root) / "sequence_tranches.json"
    return DictLedger(json.loads(path.read_text()) if path.exists() else state, path)


def freeze(tmp_path, *, seen=False, **kw):
    receipt_path = write_receipt(tmp_path)
    state, results = ledger_with(tmp_path, seen)
    values = dict(receipt_path=receipt_path, tau={"pLDDT": 3., "ipTM": .05, "scRMSD": .5},
                  rationale="lambda0 panel change plus absolute floors; explicit allowed deterioration",
                  reviewer="fixture reviewer", ledger=file_ledger(tmp_path, state), archive_results=results,
                  absolute_floor=dict(STRUCTURAL_FLOOR), origin=ORIGIN,
                  evaluator_profile_sha256=digest("eval"), target_profile_sha256=digest("target"))
    values.update(kw)
    return cal.freeze_tau(tmp_path, **values)


def status(root, **kw):
    values = dict(observation_profile="canonical_af2_binder_aligned", solver_profile_sha256=LOW_PH_OFF_SHA,
                  evaluator_profile_sha256=digest("eval"), target_profile_sha256=digest("target"))
    values.update(kw)
    return cal.tau_status(root, **values)
