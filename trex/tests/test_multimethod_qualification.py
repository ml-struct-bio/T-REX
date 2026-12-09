from trex.decision_rule_profiles import a5x_decision_rules
import pytest


def test_active_control_requires_live_native_due_review():
    from types import SimpleNamespace
    from trex.campaign.runtime import WorkerSlot
    from scripts.qualify_multimethod_loop import active_control_inventory
    process = SimpleNamespace(pid=17, poll=lambda: None)
    slot = WorkerSlot(0, '0', proc=process, cand=SimpleNamespace(candidate_id='native'), launched_at=100.)
    batch = {'batch_sealed': False, 'next_review_after_s': 60}
    state = {'batches': {'native': batch}}
    assert not active_control_inventory(state, [slot], now=159.)
    assert active_control_inventory(state, [slot], now=160.)[0]['pid'] == 17
    batch['batch_sealed'] = True
    assert not active_control_inventory(state, [slot], now=170.)
    batch['batch_sealed'] = False
    batch['stop_requested'] = True
    assert not active_control_inventory(state, [slot], now=170.)
    batch['stop_requested'] = False
    process.poll = lambda: 0
    assert not active_control_inventory(state, [slot], now=170.)
    process.poll = lambda: None
    slot.cand = SimpleNamespace(candidate_id='canonical_evaluation')
    assert not active_control_inventory(state, [slot], now=170.)


def test_control_diagnostic_cannot_qualify_full_feedback(tmp_path):
    from scripts.qualify_multimethod_loop import control_diagnostic, finish_control_qualification
    from trex.execution.acceptance_scope import validate
    checked = []
    def control(number):
        assert number == 1
        finish_control_qualification({'valid': True, 'abstain': False, 'applied_action_count': 1},
            drain=lambda: checked.append('drained'), restart=lambda: checked.append('reopened'))
    result = control_diagnostic({'qualification_stage': 'existing_work_control'},
        control=control, restart=lambda: {'status': 'passed'})
    assert checked == ['drained', 'reopened']
    with pytest.raises(ValueError, match='Incomplete core acceptance'):
        validate(result, {'observation_profile': 'canonical_af2_binder_aligned'},
                 'de_novo_feedback', source_root=tmp_path)
    def abstain(_):
        finish_control_qualification({'valid': True, 'abstain': True, 'applied_action_count': 0},
            drain=lambda: pytest.fail('no action'), restart=lambda: pytest.fail('no action'))
    with pytest.raises(ValueError, match='Typed existing-work control'):
        control_diagnostic({'qualification_stage': 'existing_work_control'}, control=abstain,
            restart=lambda: pytest.fail('must not hide uncovered control'))


def test_continued_qualification_ticks_preserve_default_and_avoid_prior_names():
    from scripts.qualify_multimethod_loop import qualification_tick
    assert qualification_tick({}, "multi_control", 3) == ("multi_control", 3)
    spec = {"tick_namespace": "continued_", "tick_number_offset": 1}
    assert qualification_tick(spec, "multi001", 1) == ("continued_multi001", 2)
    assert qualification_tick(spec, "multi_control", 3) == ("continued_multi_control", 4)
    for invalid in ({"tick_namespace": None}, {"tick_number_offset": True},
                    {"tick_number_offset": -1}):
        with pytest.raises(ValueError):
            qualification_tick(invalid, "multi001", 1)
from dataclasses import replace

from scripts.qualify_multimethod_loop import check_manifest_files, native_domain_contract
from trex.af2_observation import file_sha256
from trex.campaign_contract import native_parameters
from trex.tests.fixtures.configured_tranche_size import eight_campaign, campaign  # noqa: F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401


@pytest.mark.parametrize('control', [
    {'valid': True, 'abstain': True, 'applied_action_count': 0},
    {'valid': False, 'abstain': False, 'applied_action_count': 0},
    {'valid': True, 'abstain': False, 'applied_action_count': 0},
])
def test_control_coverage_gate_keeps_abstain_and_unapplied_decisions_unqualified(control):
    from scripts.qualify_multimethod_loop import finish_control_qualification
    def unexpected():
        pytest.fail('An unqualified control must not reach drain or restart')
    with pytest.raises(ValueError, match='Typed existing-work control not demonstrated'):
        finish_control_qualification(control, drain=unexpected, restart=unexpected)


def test_control_drain_failure_cannot_be_reported_as_restart_success():
    from scripts.qualify_multimethod_loop import finish_control_qualification
    def failed_drain():
        raise TimeoutError('allocation deadline')
    with pytest.raises(TimeoutError, match='allocation deadline'):
        finish_control_qualification({'valid': True, 'abstain': False, 'applied_action_count': 1},
            drain=failed_drain, restart=lambda: pytest.fail('Must not qualify after drain failure'))


@pytest.mark.parametrize('active', [False, True])
@pytest.mark.parametrize('review_after', [None, 450])
def test_operator_fixture_uses_normal_resource_transaction_and_keeps_actor(eight_campaign, monkeypatch, active, review_after):
    import time
    from scripts.qualify_multimethod_loop import admit_operator_bootstrap
    from trex.execution import campaign_runtime as runtime
    adapter, evidence = eight_campaign
    adapter.config['mode'] = 'adaptive_qualification'
    cap = {'executable': True, 'requires_parent_pdb': False, 'operator_id': 'rfdiffusion3',
        'lane_id': 'generation', 'resource_class': 'low', 'runtime_bucket_id': 'fixture',
        'native_parameters': {'num_samples': {'type': 'integer', 'minimum': 1, 'maximum': 32}},
        'output_bound_semantics': {'kind': 'qualified_exact_parameter_bound', 'parameter': 'num_samples', 'default': 8}}
    monkeypatch.setattr(runtime, 'capabilities', lambda adapter: {'rfdiffusion3': cap})
    setup = {'authority': 'operator_qualification_fixture', 'method_family': 'rfdiffusion3',
             'native_parameters': {'num_samples': 16}, 'native_cap_s': 600}
    spec = {'operator_bootstrap': setup, 'wall_limit_s': 7200}
    if review_after is not None:
        setup['next_review_after_s'] = review_after
    if active:
        family = 'esmfold2_design'
        cap.update(operator_id=family, native_parameters={
            'num_designs': {'type': 'integer', 'minimum': 1, 'maximum': 32},
            'binder_length': {'type': 'integer', 'minimum': 50, 'maximum': 120}},
            output_bound_semantics={'kind': 'qualified_exact_parameter_bound', 'parameter': 'num_designs', 'default': 4})
        monkeypatch.setattr(runtime, 'capabilities', lambda adapter: {family: cap})
        setup.update(method_family=family, native_parameters={'num_designs': 4, 'binder_length': 50})
        spec.update(control_fixture='active_native_v1', binder_length=50)
    before = adapter.ledger.read()
    for change in ({'authority': 'model'}, {'native_parameters': {'num_samples': 8}},
                   {'native_cap_s': float('nan')}, {'next_review_after_s': 600},
                   {'next_review_after_s': 0}, {'next_review_after_s': True},
                   {'next_review_after_s': float('nan')}):
        with pytest.raises(ValueError):
            admit_operator_bootstrap(adapter, {**spec, 'operator_bootstrap': {**setup, **change}},
                                     evidence=evidence, now=time.time())
        assert adapter.ledger.read() == before
    receipt = admit_operator_bootstrap(adapter, spec, evidence=evidence, now=time.time())
    pending = []
    runtime.queue_approved_generation(adapter, pending)
    assert pending == [receipt['candidate_id']]
    batch = adapter.ledger.read()['batches'][receipt['candidate_id']]
    assert batch['approved_candidate']['config_delta'] == setup['native_parameters']
    assert batch['approved_candidate']['intent_contract']['qualification_authority'] == setup['authority']
    assert receipt['authority'] == setup['authority']
    assert batch['cap_gpu_h'] == pytest.approx(600/3600)
    assert batch['next_review_after_s'] == (60 if review_after is None else review_after)


def test_applied_tail_evaluation_drains_before_restart_and_abstain_does_not_force_tail(eight_campaign):
    """CPU controller boundary, real action transaction; not a model/native receipt."""
    from scripts.qualify_multimethod_loop import (control_work_inventory,
        verify_completed_restart, finish_control_qualification)
    from trex.execution import campaign_runtime as runtime
    from trex.execution.control_actions import apply_actions
    from trex.tests.fixtures.campaign_control import action, built, launch
    from trex.tests.fixtures.sequence_tranches import row, drain
    adapter, evidence = eight_campaign
    _, candidate = built(evidence)
    candidate = replace(candidate, config_delta={'num_sequences': 16})
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=.01)],
                  [candidate], decision_id='g', selected_launches=[launch(candidate)])
    ledger, cid = adapter.ledger, candidate.candidate_id
    ledger.offer(cid, rows=[row(ledger, n) for n in range(16)])
    ledger.charge_generation(cid, cumulative_gpu_h=.001, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    # The shared CPU action fixture adds runtime capability metadata after
    # construction. Resume must use the original frozen config, not that overlay.
    import json
    frozen_config = json.loads((adapter.archive.root / 'tranche_controller_config.json').read_text())
    def reopen():
        return verify_completed_restart(adapter, target=adapter.target,
            target_pdb=adapter.target_pdb, config=frozen_config)
    before = ledger.read()
    assert reopen()['status'] == 'passed'
    assert ledger.read() == before  # restart never admits the eight unselected sequences
    inventory = control_work_inventory(before)
    assert inventory['unclaimed_tail_by_batch'][cid] == 8
    assert inventory['unsealed_batches'] == inventory['unsealed_rounds'] == []
    current = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    proposal = action(current, None, verb='evaluate_more', kind='batch', local=cid)
    applied = apply_actions(adapter, current.task_context, [proposal], [], decision_id='more')
    assert applied.responses[proposal['request_id']]['admitted'] == 8
    # Restarting immediately after new L admission is invalid.
    with pytest.raises(ValueError, match='drained admitted L'):
        reopen()
    assert finish_control_qualification(
        {'valid': True, 'abstain': False, 'applied_action_count': len(applied.responses)},
        drain=lambda: drain(ledger), restart=reopen)['status'] == 'passed'
    assert len(ledger.read()['obligations']) == 16
    assert control_work_inventory(ledger.read())['unclaimed_tail_by_batch'][cid] == 0


PLUGINS = ("trex_pxdesign.adapter:create_adapter,trex_esmfold2.adapter:design,"
           "trex_bindcraft2.adapter:create_adapter,trex_rfdiffusion3.adapter:create_adapter,"
           "trex_proteinmpnn.adapter:create_adapter")
FAMILIES = ["complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts",
            "bindcraft2", "rfdiffusion3", "pxdesign", "esmfold2_design", "proteinmpnn_redesign"]


@pytest.mark.parametrize('pool_complete', [False, True])
def test_complete_admitted_tranche_allows_feedback_without_forcing_tail(pool_complete):
    from scripts.qualify_multimethod_loop import wave_has_canonical_feedback
    assert wave_has_canonical_feedback({'tranche_evaluation_complete': True,
        'valid_canonical_evaluation_complete': 8, 'pool_evaluation_complete': pool_complete})


@pytest.mark.parametrize('complete,count', [(False, 8), (True, 0), (False, 0)])
def test_incomplete_or_empty_canonical_tranche_does_not_qualify_feedback(complete, count):
    from scripts.qualify_multimethod_loop import wave_has_canonical_feedback
    assert not wave_has_canonical_feedback({'tranche_evaluation_complete': complete,
        'valid_canonical_evaluation_complete': count, 'pool_evaluation_complete': False})


@pytest.fixture
def plugins(monkeypatch):
    import sys
    from pathlib import Path
    from trex.backend_extensions import clear_backend_adapter_cache
    root = Path(__file__).resolve().parents[2]
    for src in sorted((root / "plugins").glob("*/src")):
        monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", PLUGINS)
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    for key in ("TREX_METHOD_SEARCH_PROFILE", "TREX_OFFICIAL_BINDER_DEFAULTS"):
        monkeypatch.delenv(key, raising=False)
    clear_backend_adapter_cache()
    yield
    clear_backend_adapter_cache()


@pytest.mark.parametrize("mcts_default", ["native_generic", "paper_app_i4_v1"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_domain_contract_contains_official_and_initial_defaults(plugins, monkeypatch, family, mcts_default):
    """No smoke cap and no required counts; omission runs the official/initial default."""
    from trex.methods.official_defaults import containment_problems, parameters as official
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", mcts_default)
    domain, bound = native_domain_contract(family, length_range=(50, 120))
    assert containment_problems(family, domain, mcts_default=mcts_default) == []
    assert all(rule.get("required") is not True for name, rule in domain.items() if name != "binder_length")
    cap = {"native_parameters": domain}
    native_parameters(cap, {"binder_length": 80} if "binder_length" in domain else {})  # all omitted is valid
    for name, row in official(family, mcts_default=mcts_default).items():
        native_parameters(cap, {name: row["official"], **({"binder_length": 80} if "binder_length" in domain else {})})
    if family in {"pxdesign", "esmfold2_design"}:
        assert domain["binder_length"] == {"type": "integer", "minimum": 50, "maximum": 120, "required": True}
    if family == "pxdesign":
        assert domain["num_samples"]["maximum"] >= 500 and bound == {
            "kind": "qualified_exact_parameter_bound", "parameter": "return_topk", "default": 5}
    if family == "rfdiffusion3":
        assert bound["default"] == 8


@pytest.mark.parametrize('family', FAMILIES)
def test_resolved_quota_changes_only_evaluation_bound(plugins, family):
    old_domain, old_bound = native_domain_contract(family, length_range=(50, 120))
    domain, bound = native_domain_contract(family, length_range=(50, 120),
                                         evaluation_config={'evaluation_tranche_size': 8})
    assert domain == old_domain
    if old_bound['kind'] == 'bounded_initial_tranche':
        assert bound == {**old_bound, 'initial_unique_limit': 8}
    else:
        assert bound == old_bound


def test_shakedown_smoke_domains_are_rejected_by_containment():
    """Smoke domains (required counts, width 2, one sample) never pass the default-containment check."""
    from trex.methods.official_defaults import containment_problems
    smoke = {k: {"type": "integer", "minimum": n, "maximum": n, "required": True}
             for k, n in {"nsamples": 1, "batch_size": 1, "beam_width": 2, "n_branch": 2}.items()}
    problems = containment_problems("complexa_beam", smoke)
    assert any("required" in p for p in problems) and any("official default 4" in p for p in problems)
    px = {"num_samples": {"type": "integer", "minimum": 1, "maximum": 2, "required": True},
          "binder_length": {"type": "integer", "minimum": 80, "maximum": 80, "required": True}}
    problems = containment_problems("pxdesign", px, qualified_length=(80, 80), initial_length=(50, 120))
    assert any("500" in p for p in problems) and any("does not contain the initial length range" in p for p in problems)


def test_frozen_input_and_source_cannot_be_substituted(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("one")
    runtime = tmp_path / "runtime.json"
    runtime.write_text("{}")
    spec = {"source_root": str(tmp_path), "source_hashes": {"source.py": file_sha256(source)},
            "input_hashes": {str(runtime): file_sha256(runtime)}}
    check_manifest_files(spec)
    runtime.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="Changed qualification input"):
        check_manifest_files(spec)
    runtime.write_text("{}")
    source.write_text("two")
    with pytest.raises(ValueError, match="Changed source"):
        check_manifest_files(spec)


def test_source_manifest_cannot_escape_source_root(tmp_path):
    with pytest.raises(ValueError, match="Invalid relative"):
        check_manifest_files({"source_root": str(tmp_path), "source_hashes": {"../a": "unused"}, "input_hashes": {}})


@pytest.mark.parametrize('drift', [None, 'runner', 'controller', 'missing_runner'])
def test_qualification_preflight_matches_executable_runner_before_provider_or_gpu(tmp_path, drift):
    import json
    from trex.execution.tranche_controller import evaluator_profile
    runner = tmp_path / 'trex/runner.py'
    runner.parent.mkdir(); runner.write_text('current runner')
    report = {'evaluator_provenance': {'source_files': {},
        'runner_files': {'runner.py': file_sha256(runner)}, 'weights': {}}, 'scoring_protocol': {}}
    config = {'evaluator_profile': evaluator_profile(report)}
    if drift == 'runner':
        runner.write_text('changed runner')
    elif drift == 'controller':
        config['evaluator_profile'] = {'stale': True}
    elif drift == 'missing_runner':
        report['evaluator_provenance']['runner_files'] = {}
    preflight = tmp_path / 'report.json'; preflight.write_text(json.dumps(report))
    controller = tmp_path / 'config.json'; controller.write_text(json.dumps(config))
    spec = {'source_root': str(tmp_path), 'source_hashes': {}, 'input_hashes': {},
            'evaluator_preflight': str(preflight), 'controller_config': str(controller)}
    if drift is None:
        check_manifest_files(spec)
    else:
        with pytest.raises(ValueError, match='Evaluator preflight differs'):
            check_manifest_files(spec)


def test_historical_optional_contracts_keep_their_semantics():
    assert native_parameters({"native_parameters": {"count": {"minimum":1,"maximum":2}}}, {}) == {}


@pytest.mark.parametrize("prefix", ["", "refold_"])
def test_fixed_metric_namespaces_keep_units_and_reject_missing_or_nan(prefix):
    from scripts.qualify_native_receipt import verify_fixed_metrics
    raw = {"plddt": .85, "i_pae": .2, "binder_scrmsd_ca": .7}
    canonical = {"pLDDT": 85., "iPAE": .2, "binder_scRMSD": .7}
    metrics = {prefix+k:v for k,v in canonical.items()}
    verify_fixed_metrics(metrics, raw)
    for wrong in (.85, float("nan"), True):
        with pytest.raises(ValueError, match="disagreement"):
            verify_fixed_metrics({**metrics, prefix+"pLDDT":wrong}, raw)
    with pytest.raises(ValueError, match="Partial"):
        verify_fixed_metrics({prefix+"pLDDT":85.}, raw)
    with pytest.raises(ValueError, match="No complete"):
        verify_fixed_metrics({}, raw)


def test_two_archived_metric_namespaces_must_both_agree():
    from scripts.qualify_native_receipt import verify_fixed_metrics
    raw = {"plddt": .85, "i_pae": .2, "binder_scrmsd_ca": .7}
    canonical = {"pLDDT":85., "iPAE":.2, "binder_scRMSD":.7}
    both = {**canonical, **{"refold_"+k:v for k,v in canonical.items()}}
    verify_fixed_metrics(both, raw)
    with pytest.raises(ValueError, match="disagreement"):
        verify_fixed_metrics({**both,"refold_iPAE":6.2}, raw)


def test_scheduler_evidence_counts_concurrency_and_idle_causes(tmp_path):
    """Idle-cause accounting and concurrent workers come from real SchedulerMeter observations;
    a single-worker trace never reports concurrency."""
    from types import SimpleNamespace
    from scripts.qualify_multimethod_loop import scheduler_evidence
    from trex.execution.scheduler_accounting import SchedulerMeter, read_observations

    class Proc:
        def __init__(self, done):
            self.done = done

        def poll(self):
            return 0 if self.done else None

    healthy = {"evaluator_health": "healthy", "blocks_planning": False}
    idle = SimpleNamespace(busy=False, proc=None)
    running = SimpleNamespace(busy=True, proc=Proc(False))
    meter = SchedulerMeter(tmp_path, started_at=0.)
    meter.observe([idle, idle], barrier=healthy, ready_L=0, pending_generation=0, now=36., activity="awaiting_llm")
    meter.observe([running, idle], barrier=healthy, ready_L=1, pending_generation=0, now=72.)
    meter.observe([running, running], barrier=healthy, ready_L=0, pending_generation=0, now=108.)
    meter.observe([idle, idle], barrier=healthy, ready_L=0, pending_generation=0, now=144.)
    evidence = scheduler_evidence(read_observations(tmp_path))
    assert evidence["max_concurrent_busy_workers"] == 2 and evidence["concurrent_workers_observed"] is True
    assert set(evidence["idle_by_cause_gpu_h"]) == {"startup", "awaiting_llm", "ready_L_dispatch_delay"}
    assert abs(evidence["idle_by_cause_gpu_h"]["ready_L_dispatch_delay"] - 0.01) < 1e-12

    single = tmp_path / "single"
    single.mkdir()
    meter = SchedulerMeter(single, started_at=0.)
    meter.observe([running, idle], barrier=healthy, ready_L=0, pending_generation=0, now=36.)
    meter.observe([running, idle], barrier=healthy, ready_L=0, pending_generation=0, now=36.)  # zero-length
    meter.observe([idle, idle], barrier=healthy, ready_L=0, pending_generation=0, now=72.)
    evidence = scheduler_evidence(read_observations(single))
    assert evidence["max_concurrent_busy_workers"] == 1 and evidence["concurrent_workers_observed"] is False
    assert scheduler_evidence({})["intervals"] == 0
def test_local_qualification_separates_server_and_workers():
    import pytest
    from scripts.qualify_multimethod_loop import qualification_allocation
    from trex.llm.profiles import get_profile
    for name in ('sonnet55_medium_v1', 'opus5_32k_medium', 'qwen_v1'):
        profile = get_profile(name)
        spec = dict(llm_profile=name, llm_model=profile.requested_model, scientific_worker_gpus=2)
        local = profile.provider == 'vllm'
        if local:
            spec['llm_gpu'] = '2'
        assert qualification_allocation(spec, 2 + int(local)) == 2
        with pytest.raises(ValueError, match='allocation differs'):
            qualification_allocation(spec, 4)
        with pytest.raises(ValueError, match='non-worker GPU'):
            qualification_allocation({**spec, 'llm_gpu': '0'}, 3)
        with pytest.raises(ValueError, match='model differs'):
            qualification_allocation({**spec, 'llm_model': 'unverified'}, 3)


def test_qwen_scoped_options_bind_both_role_endpoints(monkeypatch):
    from scripts.qualify_multimethod_loop import scoped_role_options
    from scripts.qualify_denovo_loop import with_role_model
    from trex.live_tick import LiveTickConfig
    from trex.llm.profiles import get_profile
    profile = get_profile('qwen_v1')
    endpoint = 'http://127.0.0.1:12361/v1'
    monkeypatch.setenv('TREX_VLLM_BASE_URL', endpoint)
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    spec = dict(llm_profile=profile.name, llm_model=profile.requested_model, provider_timeout_s=profile.timeout_s)
    config = {'acceptance_scope_version': 'scoped_v1', 'campaign': {
        'llm_profile_sha256': profile.as_record()['profile_sha256'],
        'provider_limits': {'max_output_tokens_per_call': profile.max_tokens}}}
    role = scoped_role_options(spec, config)
    cfg = with_role_model(LiveTickConfig(), spec['llm_model'], base_url=role['base_url'])
    assert cfg.planner.base_url == cfg.supervisor.base_url == endpoint
    assert role['enable_thinking'] and role['capture_thinking']


def test_scoped_roles_use_exact_medium_profile_and_reject_mismatch(monkeypatch):
    import os
    import pytest
    from scripts.qualify_multimethod_loop import scoped_role_options
    from trex.llm.profiles import PROFILES
    from trex.execution.acceptance_scope import VERSION
    for variable in ('TREX_ASSESSMENT_PROFILE',):
        monkeypatch.setenv(variable,'legacy')
    profile=PROFILES['opus5_32k_medium']
    config={'acceptance_scope_version':VERSION,'campaign':{
        'llm_profile_sha256':profile.as_record()['profile_sha256'],
        'provider_limits':{'max_output_tokens_per_call':profile.max_tokens}}}
    spec={'llm_profile':profile.name,'llm_model':profile.requested_model,'provider_timeout_s':profile.timeout_s}
    role=scoped_role_options(spec,config)
    assert role['effort']=='medium' and role['max_tokens']==32768
    assert os.environ['TREX_ASSESSMENT_PROFILE']=='legacy'
    with pytest.raises(ValueError,match='role settings differ'):
        scoped_role_options({**spec,'provider_timeout_s':1},config)
