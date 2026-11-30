"""Fixtures and helpers that ``test_feasibility_authority.py`` shares with other test modules."""

from copy import deepcopy
from dataclasses import replace
from trex.execution import campaign_runtime as runtime
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import campaign


def adaptive_checked_campaign(campaign, tmp_path, monkeypatch):
    """Initialize an actual adaptive controller; the shared fixture is fixed-mode."""
    from trex.archive import Archive
    from trex.execution.tranche_controller import TrancheController
    from trex.identity import digest
    (original, evidence) = campaign
    config = deepcopy(original.config)
    config.update(mode='adaptive_qualification', explicit_adaptive_qualification=True)
    config['campaign']['provider_limits'] = {'max_attempts': 2, 'max_output_tokens_per_call': 128, 'max_prompt_bytes': 8192}
    archive = Archive(tmp_path / 'adaptive-archive')
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', '')
    adapter = TrancheController(archive, target=original.target, target_pdb=original.target_pdb, config=config)
    assert adapter.adaptive is True
    adapter.ledger.qualify_evaluator(receipt_sha256=digest('fixture_only'), healthy=True)
    for parent in original.archive.iter_records(ResultRecord):
        archive.append(parent)
    clean = replace(evidence, task_context={})
    return (adapter, replace(clean, task_context=runtime.project(adapter, clean)))
