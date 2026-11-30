"""Exercise migrated benchmark entrypoints without making provider requests."""
from types import SimpleNamespace

from trex.llm.claude_cli_client import DEFAULT_MODEL


def test_repeatability_records_cli_sampling_and_usage(monkeypatch):
    from benchmarks.llm_validation import supervisor_repeatability as benchmark
    monkeypatch.setattr(benchmark, 'call_supervisor', lambda *a, **k: SimpleNamespace(
        valid=True, confidence=0.7, fail_reason=None, candidate_decisions=[],
        mode_mixture={'exploit':0.3,'explore':0.4,'rescue':0.3},
        usage={'attempt_count':1,'resolved_models':['fixture-model']}))
    args = SimpleNamespace(model=DEFAULT_MODEL, base_url='', max_tokens=4096,
                           repeats=2, temperatures=None)
    report = benchmark.run_smoke(args)
    assert report['summary']['n_valid'] == 2
    assert report['summary']['wall_clock_s'] >= 0
    assert all(r['temperature'] is None and not r['temperature_supported'] for r in report['records'])
    assert all(r['usage']['attempt_count'] == 1 for r in report['records'])


def test_planner_benchmark_runs_all_cases_without_sampling_override(monkeypatch):
    from benchmarks.llm_validation import planner_validation as benchmark
    from trex.schemas import PlannerOutput
    monkeypatch.setattr(benchmark, 'call_planner', lambda *a, **k: PlannerOutput(
        valid=False, abstain=False,  fail_reason='offline fixture',
        cards=[], rationale='', raw_text='', usage={}))
    args = SimpleNamespace(model=DEFAULT_MODEL, base_url='', max_tokens=4096,
                           repeats=1, enable_thinking=False, temperature=None,
                           prompt_variant='default', stress_only=False, include_stress=False)
    report = benchmark.run_smoke(args)
    assert report['summary']['total_calls'] == 5
    assert report['summary']['valid_calls'] == 0
