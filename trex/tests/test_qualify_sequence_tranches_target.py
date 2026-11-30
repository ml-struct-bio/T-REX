"""Fixed-harness target profile: a redesign parent's target chains in
another frame must not redefine the campaign target profile."""
import pytest

from scripts.qualify_sequence_tranches import qualification_target
from trex.af2_observation import file_sha256
from trex.output_identity import chain_sequences


def _pdb(path, chains, shift=0.0):
    lines, serial = [], 1
    for chain, residues in chains.items():
        for number, name in enumerate(residues, start=1):
            for atom, element in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
                x = shift + number * 3.8 + serial * 0.01
                lines.append(f"ATOM  {serial:5d}  {atom:<3s} {name} {chain}{number:4d}    "
                             f"{x:8.3f}{1.0:8.3f}{2.0:8.3f}  1.00 10.00           {element}")
                serial += 1
        lines.append("TER")
    path.write_text("\n".join(lines + ["END"]) + "\n")
    return path


def test_campaign_target_replaces_parent_frame_and_requires_same_sequences(tmp_path):
    campaign = _pdb(tmp_path / "campaign.pdb", {"A": ["ARG", "THR"], "B": ["ARG", "THR"]})
    parent = _pdb(tmp_path / "parent.pdb", {"A": ["ARG", "THR"], "B": ["ARG", "THR"], "D": ["GLY", "ALA"]}, 25.0)
    spec = {"campaign_target_pdb": str(campaign), "campaign_target_sha256": file_sha256(campaign)}
    out = qualification_target(spec, parent, ["A", "B"], tmp_path / "target.pdb")
    assert out.read_bytes() == campaign.read_bytes()

    # A manifest without a campaign target keeps the parent-frame extraction (different structure hash).
    legacy = qualification_target({}, parent, ["A", "B"], tmp_path / "legacy.pdb")
    assert set(chain_sequences(legacy)) == {"A", "B"} and file_sha256(legacy) != file_sha256(campaign)

    other = _pdb(tmp_path / "other.pdb", {"A": ["ARG", "THR"], "B": ["ARG", "SER"], "D": ["GLY", "ALA"]}, 25.0)
    with pytest.raises(ValueError, match="differ from the campaign target"):
        qualification_target(spec, other, ["A", "B"], tmp_path / "t2.pdb")
    with pytest.raises(ValueError, match="Campaign target changed"):
        qualification_target({**spec, "campaign_target_sha256": "0" * 64}, parent, ["A", "B"], tmp_path / "t3.pdb")
    missing = _pdb(tmp_path / "missing.pdb", {"A": ["ARG", "THR"], "D": ["GLY", "ALA"]})
    with pytest.raises(ValueError, match="differ from the campaign target"):
        qualification_target(spec, missing, ["A", "B"], tmp_path / "t4.pdb")


@pytest.mark.parametrize('chains,observation,size', [(['A'],'canonical_af2_target_aligned',16),
    (['A','B','C'],'canonical_af2_binder_aligned',8)])
def test_independent_audit_derives_target_scope(tmp_path, chains, observation, size):
    import copy
    from scripts.audit_native_tranche import audit_target_scope
    from trex.identity import digest
    parent=_pdb(tmp_path/'input.pdb',{**{c:['ARG','THR'] for c in chains},'D':['GLY']})
    sequences={c:chain_sequences(parent)[c] for c in chains}
    count=2*len(chains)
    mapping=list(range(count))
    spec={'input_pdb':str(parent),'input_sha256':file_sha256(parent),
          'target_chains':chains,'canonical_target_residues':count,'target_residue_mapping':mapping,
          'target_scope':'fixture_scope','target_id':'fixture','observation_profile':observation,
          'evaluation_tranche_size':size}
    config={'observation_profile':observation,'evaluation_tranche_size':size,
        'target_profile':{'target_chains':chains,'sequence_sha256':digest({c:list(s) for c,s in sequences.items()}),
        'residue_mapping':mapping,'mapping_sha256':digest(mapping),'scope':'fixture_scope','target_id':'fixture'}}
    result={'target_scope':'fixture_scope','target_residues':count}
    assert audit_target_scope(spec,config,result)==(sequences,count)
    for field,wrong in [('target_scope','other'),('target_residues',621)]:
        with pytest.raises(AssertionError): audit_target_scope(spec,config,{**result,field:wrong})
    for field,wrong in [('observation_profile','other'),('evaluation_tranche_size',size+1)]:
        with pytest.raises(AssertionError): audit_target_scope(spec,{**config,field:wrong},result)
    changed=copy.deepcopy(config); changed['target_profile']['sequence_sha256']=digest('other')
    with pytest.raises(AssertionError): audit_target_scope(spec,changed,result)
