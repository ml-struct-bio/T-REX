"""Independent Proton conditions and preparation preserve native input/accounting contracts."""
import pytest
from trex.proton import preparation
from trex.tests.fixtures.proton_auto_admission import trimer  # noqa: F401


def test_single_design_and_independent_lambda_seed_selection():
    from trex.proton.contracts import execution_arms
    assert list(execution_arms({})) == [{'lambda':.3, 'solver_seed':0}]
    assert list(execution_arms({'combined_lambda':.7,'solver_seed':19,'max_outputs':2})) == [
        {'lambda':.7,'solver_seed':19}, {'lambda':.7,'solver_seed':20}]


def test_more_than_eight_outputs_are_not_clipped_or_rejected(monkeypatch):
    from trex.proton.adapter import backend
    from trex.backend_extensions import validate_backend_adapter
    from trex import capability_registry as registry
    adapter = backend()
    validate_backend_adapter(adapter)
    # Register all metadata as production does: installing only the cap hid
    # lambda/seed incorrectly being multiplied into the integer work budget.
    for table in (registry.EVAL_BUDGET_CAP_PER_FAMILY, registry.EVAL_BUDGET_DEFAULTS_PER_FAMILY,
                  registry.EVAL_BUDGET_FORMULA_PER_FAMILY):
        monkeypatch.setitem(table, adapter.capability.family, table.get(adapter.capability.family))
    registry.install_extension_budget_metadata({adapter.capability.family:adapter})
    values = {'max_outputs':9, 'combined_lambda':.3, 'solver_seed':0}
    assert registry.validate_config_delta(adapter.capability, values) == (True, [])
    assert registry.compute_eval_budget(adapter.capability.family, {**values, 'solver_seed':99}) == 9


def test_consecutive_seeds_validate_native_integer_bounds_before_expanding():
    from trex.proton.contracts import execution_arms
    assert list(execution_arms({'solver_seed':2**31-1})) == [{'lambda':.3,'solver_seed':2**31-1}]
    for values in ({'solver_seed':2**31-1,'max_outputs':2}, {'max_outputs':2**31+1}):
        with pytest.raises(ValueError, match='seed'):
            execution_arms(values)


def test_preparation_enabled_when_configured_without_opt_in(tmp_path, monkeypatch):
    from trex.tests.fixtures.proton_lane_failure_boundaries import build_trimer, proton_python
    controller, _, _ = build_trimer(tmp_path, monkeypatch)
    proton_python(controller, tmp_path)
    controller.config['proton'].pop('auto_prepare_stage_a')
    assert preparation.settings(controller.config)['enabled'] is True


def test_preparation_uses_shared_capability_resolver(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime
    from trex.tests.fixtures.proton_lane_failure_boundaries import build_trimer
    controller, _, _ = build_trimer(tmp_path, monkeypatch)
    controller.config['require_qualification'] = False
    monkeypatch.setattr(campaign_runtime, 'capabilities', lambda _: {
        'proton_pottsmpnn_redesign': {'executable':True}})
    monkeypatch.setattr(campaign_runtime, '_proton_capability',
                        lambda *a, **k: pytest.fail('Must not add a certification-only preparation gate'))
    assert preparation._lane_gate(controller) is None


def test_transient_preparation_failures_do_not_permanently_exhaust_parent(tmp_path, monkeypatch):
    from trex.tests.fixtures.proton_lane_failure_boundaries import build_trimer, admit_parents
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    entry = admit_parents(controller, target, binder, tmp_path, ['d0'])[0]
    revision = 'fixture_revision'
    jobs = [{'job':{'parent_id':entry['registration_id'], 'families':["H", "D", "E", "H+D", "H+E", "D+E"],
                    'source_revision':revision}, 'state':{'status':'settled',
                    'outcome':{'transient':True, 'terminal_failures_keyed':[]}}} for _ in range(2)]
    chosen = preparation._select(controller, jobs, controller.ledger.read(), revision)
    assert chosen['parent'] is not None, chosen
    assert chosen['attempt'] == 3


def test_actual_cpu_preparation_does_not_reserve_hypothetical_designs(tmp_path):
    from trex.tests.fixtures.simple_controller_goal_budget import shared_ledger
    from trex.tests.fixtures.sequence_tranches import reserve
    ledger = shared_ledger(tmp_path)
    reserve(ledger, "core", native_cap_gpu_h=9.5, native_max_outputs=1)
    config = {"reservation":{"gpu_h":0., "cpu_core_h":.1}}
    assert preparation._budget_reason(None, ledger.read(), config, new_blocks=1000) is None
    config["reservation"]["cpu_core_h"] = ledger.read()["ph_limits"]["cpu_core_h"] + 1
    assert "CPU budget" in preparation._budget_reason(None, ledger.read(), config)


@pytest.mark.parametrize('count', [1, 9, 1025, 2**31 - 19])
def test_mixed_plan_selected_conditions_reach_controller_reservation(trimer, tmp_path, count):
    """Real registry/request/controller wiring; native inference is tested separately."""
    import sys
    import time
    from pathlib import Path
    from types import SimpleNamespace
    from trex.af2_observation import file_sha256
    from trex.proton.registry import register_plan, execution_contract
    from trex.tests.fixtures.proton_auto_admission import admitted, prepared
    controller, parent = admitted(trimer, tmp_path)
    plan = register_plan(controller, parent_id=parent['registration_id'], family='H+D',
        prepared_root=prepared(controller,parent,tmp_path,'H+D'))
    controller.config['proton'].update(python=sys.executable,python_sha256=file_sha256(Path(sys.executable)))
    candidate = SimpleNamespace(candidate_id='independent_proton', method_family='proton_pottsmpnn_redesign',
        parent_result_id=parent['local_ref']['local_id'], intent_contract={},
        config_delta={'center_plan_id':plan['center_plan_id'],'combined_lambda':.7,'solver_seed':19,
            'max_outputs':count,'resource_lease':{'max_worker_gpu_h':.05,'lease_expires_at':time.time()+600}})
    candidate.intent_contract={'proton_execution':execution_contract(controller,candidate)}
    request=candidate.intent_contract['proton_execution']['request']
    assert request['mode']=='campaign_design'
    from trex.proton.contracts import request_arms
    selected = request_arms(request)
    assert len(selected) == count
    assert selected[0] == {'lambda':.7,'solver_seed':19}
    assert selected[-1] == {'lambda':.7,'solver_seed':19+count-1}
    assert 'design_keys' not in candidate.intent_contract['proton_execution']
    controller.reserve_candidates([candidate],request_id='independent_mixed')
    state=controller.ledger.read()
    batch=state['batches'][candidate.candidate_id]
    assert batch.get('admission_mode')!='paired_block'
    assert state['rounds'][batch['round_ids'][0]]['quota']==min(16,count)

