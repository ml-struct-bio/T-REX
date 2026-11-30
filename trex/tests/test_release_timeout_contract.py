"""Final execution outcome must agree with its durable timeout evidence."""
import json
from unittest.mock import MagicMock

import pytest
import yaml

from trex.campaign.config import ConfigError, load_campaign
from trex.execution.worker_supervision import supervise_worker_slots
from trex.execution.adaptive_progress import AdaptiveDecision, AdaptiveTimeoutConfig, ProgressEvidence
from trex.tests.fixtures.public_cli import _custom_campaign
from trex.tests.fixtures.worker_supervision import FakeProcess, _dependencies, _worker_slot


@pytest.mark.parametrize('campaign_deadline,reason', [(None, 'configured-worker-ceiling'),
                                                       (150., 'campaign-deadline')])
def test_hard_stop_audit_and_salvage_agree(tmp_path, monkeypatch, capsys, campaign_deadline, reason):
    slot = _worker_slot('protenix_v2', FakeProcess(return_code=None))
    slot.out_dir = tmp_path
    deps = _dependencies(hard_ceiling_seconds=60.)
    monkeypatch.setenv('TREX_WORKER_TIMEOUT_S', '{"protenix_v2":60}')
    evidence = ProgressEvidence(3, 3, 0, 190., False, 0, None)
    monkeypatch.setattr('trex.execution.worker_supervision.read_progress', lambda *a, **k: evidence)
    monkeypatch.setattr('trex.execution.adaptive_progress.result_progress', lambda *a, **k: evidence)
    # A would-be extension is vetoed by the same final rule used by the worker.
    monkeypatch.setattr('trex.execution.worker_supervision.adaptive_timeout_decision',
                        lambda **k: AdaptiveDecision(None, 'finite_progress_extension', 300., 140., evidence))
    report = supervise_worker_slots([slot], archive=object(), target=MagicMock(target_id='toy'),
                                    auto_chain_sequence=[0], dependencies=deps, clock=lambda: 200.,
                                    campaign_deadline=campaign_deadline,
                                    adaptive_config=AdaptiveTimeoutConfig(enabled=True))
    assert report.timed_out_workers == 1
    deps.terminate_worker_process.assert_called_once()
    assert deps.parse_worker_output.call_args.kwargs['return_code'] == -1
    assert deps.parse_worker_output.call_args.kwargs['elapsed_gpu_hours'] == pytest.approx(100 / 3600)
    audit = json.loads((tmp_path/'trex_timeout_decisions.jsonl').read_text())
    assert audit['decision']['timeout_reason'] == reason
    assert audit['decision']['extension_s'] == 0
    assert audit['proposed_decision']['reason'] == 'finite_progress_extension'
    text = capsys.readouterr().out
    assert reason in text and 'finite progress;' not in text and 'floor=' not in text


def test_resolved_campaign_rejects_unknown_timeout_family(tmp_path):
    path = _custom_campaign(tmp_path)
    config = yaml.safe_load(path.read_text())
    config.setdefault('execution', {})['worker_timeout_s'] = {'protenix_v222': 900}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match='worker_timeout_s contains unknown.*protenix_v222'):
        load_campaign(path)
    # A registered but currently disabled family remains a valid reusable limit.
    config['execution']['worker_timeout_s'] = {'complexa_fk_steering': 900}
    path.write_text(yaml.safe_dump(config))
    assert load_campaign(path).config.execution.worker_timeout_s == {'complexa_fk_steering': 900}
