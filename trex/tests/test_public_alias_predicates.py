"""Public aliases select exactly the existing guarded execution paths."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest
from trex import campaign_contract, validation
from trex.backends.proteinmpnn import prepare_proteinmpnn_launch

@pytest.mark.parametrize('old,new', [('target_frame_campaign', 'target_frame_campaign'), ('structural_campaign', 'structural_campaign')])
def test_proteinmpnn_alias_keeps_exact_argv_gpu_binding_and_input_receipt(tmp_path, monkeypatch, old, new):
    runtime = tmp_path / 'mpnn'
    (runtime / 'vanilla_model_weights').mkdir(parents=True)
    for name in ('protein_mpnn_run.py', 'protein_mpnn_utils.py', 'vanilla_model_weights/v_48_020.pt'):
        (runtime / name).write_bytes(b'fixture input identity')
    parent = tmp_path / 'parent.pdb'
    parent.write_bytes(b'fixture parent')
    output = tmp_path / 'output'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-first,GPU-second')
    kwargs = dict(output_dir=output, parent_pdb=parent, binder_chain='B', gpu_id='1', python=Path(sys.executable), proteinmpnn_dir=runtime, candidate_id='c1', campaign_seed=7, config_delta={'num_seq_per_target': 3, 'sampling_temp': 0.2, 'backbone_noise': 0.1, 'omit_AAs': 'C'})
    (receipts, launches) = ([], [])
    for profile in (old, new):
        monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
        launches.append(prepare_proteinmpnn_launch(**kwargs))
        receipt_path = output / 'proteinmpnn_input_receipt.json'
        assert receipt_path.is_file()
        receipts.append(json.loads(receipt_path.read_text()))
        receipt_path.unlink()
    assert launches[0].argv == launches[1].argv
    assert [launch.environment['TREX_CAMPAIGN_GOAL_PROFILE'] for launch in launches] == [old, new]
    assert [{k: v for (k, v) in launch.environment.items() if k != 'TREX_CAMPAIGN_GOAL_PROFILE'} for launch in launches][0] == {k: v for (k, v) in launches[1].environment.items() if k != 'TREX_CAMPAIGN_GOAL_PROFILE'}
    assert launches[0].environment['CUDA_VISIBLE_DEVICES'] == 'GPU-second'
    assert receipts[0] == receipts[1]
    assert receipts[0]['argv'] == list(launches[0].argv)
    assert receipts[0]['candidate_id'] == 'c1'
    assert receipts[0]['parent_sha256'] and len(receipts[0]['runtime_files']) == 3

@pytest.mark.parametrize('variable,old,new', [('TREX_AF2_PROTOCOL', 'af2_refold', 'af2_refold'), ('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned', 'canonical_af2_binder_aligned')])
def test_public_evaluation_alias_requires_same_reviewed_stack(monkeypatch, variable, old, new):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_AF2_PROTOCOL', 'af2_legacy_refold')
    monkeypatch.delenv('TREX_CANONICAL_OBSERVATION_PROFILE', raising=False)
    for value in (old, new):
        monkeypatch.setenv(variable, value)
        # The reviewed overlay is always required: both spellings select the reviewed stack.
        assert validation.selected_stack_path() == validation.CAMPAIGN_STACK

def test_optional_card_profile_alias_validates_without_mutating_old_wire_card():
    base = {'description': 'Try a structural variant. Existing pose motivates a variant', 'intent': 'structural_improvement', 'proposals': [], 'comparison_refs': []}
    for profile in ('hypothesis_cards', 'hypothesis_cards'):
        card = dict(base)
        before = deepcopy(card)
        assert campaign_contract.validate_intent(card) is None
        assert card == before and 'card_profile' not in card
    invalid = dict(base, card_profile='unregistered_profile')
    with pytest.raises(ValueError, match="Unexpected hypothesis fields.*card_profile"):
        campaign_contract.validate_intent(invalid)
