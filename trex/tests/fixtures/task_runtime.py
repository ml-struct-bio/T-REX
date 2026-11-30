"""Fixtures and helpers that ``test_task_runtime.py`` shares with other test modules."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import yaml
from trex.archive import Archive
from trex.tasks.control import load_control
from trex.tasks.profiles import digest
from trex.tests.fixtures.task_portfolio import write_bundle
from trex.tests.fixtures.evidence_methods import pdb_file, record, candidate


def live_fixture(root, monkeypatch):
    bundle = write_bundle(root, paired=False)
    target_path = pdb_file(root / 'target.pdb', binder=False)
    target_profile = bundle.path.parent / 'target.yaml'
    data = yaml.safe_load(target_profile.read_text())
    data['states']['state_a']['structure'] = {'path': str(target_path), 'sha256': digest(target_path.read_bytes()), 'chain': 'A', 'residue_numbers': [25, 370, 433]}
    target_profile.write_text(yaml.safe_dump(data))
    now = datetime.now(timezone.utc)
    path = root / 'control.yaml'
    path.write_text(yaml.safe_dump({'schema': 'trex.task-control.v1', 'bundle': str(bundle.path), 'budget_gpu_hours': 2, 'protected_gpu_hours': 0.2, 'deadline_utc': (now + timedelta(hours=4)).isoformat(), 'generation_stop_utc': (now + timedelta(hours=3)).isoformat(), 'action_caps_s': {'structure_refilter': 300}, 'max_pending': 2, 'max_evaluations_per_candidate': 1}))
    control = load_control(path)
    for (key, value) in control.environment().items():
        monkeypatch.setenv(key, value)
    archive = Archive(root / 'archive')
    structure = pdb_file(root / 'binder.pdb')
    parent = record('native', target_id='toy_a', method_family='rfdiffusion3', metrics={}, artifacts={'pdb_path': str(structure), 'pdb_sha256': digest(structure.read_bytes())})
    archive.append(parent)
    action = candidate('structure_refilter', parent_result_id=parent.result_id, refilter_role='canonical_score_conversion')
    archive.append(action)
    return (control, archive, action, SimpleNamespace(target_id='toy_a'), target_path)
