"""Resource composition and frozen-definition checks, without model/GPU calls."""
import json
from dataclasses import FrozenInstanceError
from importlib.resources import files
from pathlib import Path

import pytest

from trex.evaluation_policy import resolve, validate_binding, validate_worker_binding
from trex.methods.cards import context, card
from trex.prompt_resources import _blocks


def test_method_compatibility_views_are_exact_and_return_independent_copies():
    root = files('trex')
    original = json.loads(root.joinpath('data/config/trex/target_frame_campaign.json').read_text())
    assert context('target_frame') == original['method_context']
    a, b = context('structural'), context('structural')
    a['cards'][0]['mechanism'] = 'changed in caller'
    assert b == context('structural')
    assert a != b


def test_each_profile_card_has_one_family_owner_and_valid_hash():
    for profile in ('target_frame', 'structural'):
        ctx = context(profile)
        assert len({c['method_family'] for c in ctx['cards']}) == len(ctx['cards'])
        for value in ctx['cards']:
            assert value == card(value['method_family'], profile)


def test_prompt_index_rejects_duplicate_ownership_and_path_escape(tmp_path, monkeypatch):
    from trex import prompt_resources as module
    directory = tmp_path/'data/config/prompts'
    directory.mkdir(parents=True)
    (directory/'a.yaml').write_text('schema: trex.campaign-prompt-blocks.v1\nblocks: {key: original}\n')
    (directory/'b.yaml').write_text('schema: trex.campaign-prompt-blocks.v1\nblocks: {key: conflict}\n')
    monkeypatch.setattr(module, 'files', lambda _: tmp_path)
    try:
        for modules, expected in [(['a.yaml', 'b.yaml'], 'Duplicate'), (['../a.yaml'], 'index'),
                                  (['a.yaml', 'a.yaml'], 'index'), (['campaign.yaml'], 'index')]:
            (directory/'campaign.yaml').write_text(json.dumps({'schema':'trex.campaign-prompt-index.v1', 'modules':modules}))
            _blocks.cache_clear()
            with pytest.raises(ValueError, match=expected):
                _blocks()
    finally:
        _blocks.cache_clear()


@pytest.mark.parametrize('profile', ['canonical_af2_target_aligned', 'canonical_af2_binder_aligned'])
def test_frozen_policy_roundtrip_and_worker_checks_before_model_import(tmp_path, profile):
    policy = resolve(profile)
    config = {'observation_profile': profile, 'resolved_evaluation_policy': policy.document()}
    path = tmp_path/'controller.json'
    path.write_text(json.dumps(config))
    assert validate_binding(config, profile) == policy
    assert validate_worker_binding(profile, str(path)) == policy
    assert policy.values.axes[1].threshold == 7/31
    with pytest.raises(FrozenInstanceError):
        policy.observation_profile = 'other'
    # A self-consistent-looking declaration is not an implemented numeric override.
    config['resolved_evaluation_policy']['axes']['pLDDT']['threshold'] = 91.0
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='Frozen evaluation policy'):
        validate_worker_binding(profile, str(path))


def test_profiles_do_not_rebind_each_other_or_mutate_default_criteria():
    from trex.success_criteria import STRICT_SUCCESS
    before = dict(STRICT_SUCCESS)
    a, b = resolve('canonical_af2_target_aligned'), resolve('canonical_af2_binder_aligned')
    assert a.document()['rmsd_definition'] != b.document()['rmsd_definition']
    assert a.document()['sha256'] != b.document()['sha256']
    assert resolve('canonical_af2_target_aligned') == a
    assert STRICT_SUCCESS == before
    with pytest.raises(ValueError, match='Frozen evaluation policy'):
        validate_binding({'observation_profile':'canonical_af2_target_aligned','resolved_evaluation_policy':a.document()}, 'canonical_af2_binder_aligned')
    # Omitted authored settings use the default policy; saved explicit bindings stay exact.
    assert validate_binding({}, 'canonical_af2_target_aligned') == resolve('canonical_af2_target_aligned')


def test_all_prompt_and_method_resources_are_in_runtime_closure():
    from trex.execution.production import source_files
    root = Path(__file__).resolve().parents[2]
    closure = source_files(root)
    for directory in ('trex/data/config/prompts', 'trex/data/config/methods'):
        for path in (root/directory).iterdir():
            if path.is_file():
                assert str(path.relative_to(root)) in closure
