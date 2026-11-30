import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "llm_health", Path(__file__).resolve().parents[2] / "scripts/llm_health.py"
)
health = importlib.util.module_from_spec(spec)
spec.loader.exec_module(health)


def row(role, invoked=True, status="ok", abstain=False):
    return {
        "role": role,
        "parse_status": status,
        "abstain": abstain,
        "provider_usage": {"invoked": invoked},
    }


def test_empty_and_missing_roles_fail():
    assert not health.summarize([])["healthy"]
    assert not health.summarize([row("planner")])["healthy"]


def test_skipped_supervisor_does_not_pollute_call_denominator():
    rows = [row("planner"), row("supervisor")] + [
        row("supervisor", False, "no_hypotheses_or_candidates")
    ] * 5
    r = health.summarize(rows, min_ok=1)
    assert r["healthy"]
    assert r["roles"]["supervisor"]["calls"] == 1
    assert r["roles"]["supervisor"]["skipped_or_reused"] == 5


def test_valid_abstention_is_reported_separately():
    r = health.summarize([row("planner", abstain=True), row("supervisor")])
    assert r["healthy"]
    assert r["roles"]["planner"]["usable_responses"] == 0
    assert r["roles"]["planner"]["abstentions"] == 1


def test_failed_calls_are_not_skipped():
    r = health.summarize([row("planner", status="call_error"), row("supervisor")])
    assert not r["healthy"] and r["roles"]["planner"]["calls"] == 1


def test_archive_validation_accepts_identified_remote_weights_only(tmp_path):
    import json
    from trex.analysis import validate_archive
    from trex.provenance import PROVENANCE_SCHEMA
    path = tmp_path / 'run_provenance.json'
    payload = {
        'schema_version': PROVENANCE_SCHEMA,
        'source': {'tree_sha256': 'source'},
        'target': {'pdb_sha256': 'target'},
        'model': {'provider':'claude_cli','content_sha256':None,
                  'weights_available_locally':False,
                  'client_model':'claude-cli/claude-opus-5',
                  'runner':{'cli_version':'2.1.284','auth_method':'claude.ai','api_provider':'firstParty'}},
        'prompts':{'roles':{role:{'system_prompt_sha256':'a'*64} for role in ('planner','supervisor','critic')}},
    }
    path.write_text(json.dumps(payload))
    assert validate_archive(tmp_path)['ok']
    payload['model']['content_sha256'] = 'stale-qwen-digest'
    path.write_text(json.dumps(payload))
    assert not validate_archive(tmp_path)['ok']
    payload['model']['content_sha256'] = None
    payload['model']['runner'] = {}
    path.write_text(json.dumps(payload))
    assert not validate_archive(tmp_path)['ok']
