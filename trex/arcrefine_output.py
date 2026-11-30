"""Identity-checked official ArcRefine output; no structural success inference."""
import json
import math
from pathlib import Path

from .af2_observation import file_sha256
from .identity import canonical_sequence
from .observations.structure import read_chains, sequence


def read_official_output(directory: Path, request: dict) -> dict:
    """Require the independent final prediction and its exact sequence/chain map.

    Optimization loss or a partial trajectory is not a completed output. The
    official predictor places binder first; target chains follow input order.
    Preserve this map explicitly before preparing canonical AF2 input.
    """
    directory = Path(directory)
    config = request['official_config']
    result = json.loads((directory/'result.json').read_text())
    saved_config = json.loads((directory/'config.json').read_text())
    if saved_config['parent_sequence'] != config['parent_sequence']:
        raise ValueError('ArcRefine parent sequence changed')
    if saved_config['seed'] != config['seed']:
        raise ValueError('ArcRefine seed changed')
    for target, actual in zip(config['targets'], saved_config['targets'], strict=True):
        if any(target[k] != actual[k] for k in ('id','sequence','use_msa','template_pdb','template_chain')):
            raise ValueError('ArcRefine target input changed')
    for key in ('carryover','phase_steps','recycling_steps','sampling_steps','num_samples'):
        if key in config and config[key] != saved_config[key]:
            raise ValueError('ArcRefine native parameter changed: '+key)
    fasta = (directory/'optimized.fasta').read_text().splitlines()
    if sum(line.startswith('>') for line in fasta) != 1:
        raise ValueError('Expected one ArcRefine terminal sequence')
    child = canonical_sequence(''.join(line.strip() for line in fasta if not line.startswith('>')))
    if len(child) != len(config['parent_sequence']):
        raise ValueError('ArcRefine changed binder length')
    if result.get('optimized_sequence') != child:
        raise ValueError('ArcRefine result/FASTA sequence mismatch')
    expected = {'A':'binder', **{chr(66+i):t['id'] for i,t in enumerate(config['targets'])}}
    if result.get('fresh_prediction') is not True or result.get('prediction_chain_map') != expected:
        raise ValueError('Missing or incompatible independent ArcRefine prediction')
    pose = directory/'fresh_prediction.cif'
    chains = read_chains(pose)
    if set(chains) != set(expected) or sequence(chains['A']) != child:
        raise ValueError('ArcRefine final sequence/structure mismatch')
    for i,target in enumerate(config['targets']):
        if sequence(chains[chr(66+i)]) != target['sequence']:
            raise ValueError('ArcRefine predicted target sequence mismatch')
    metrics={}
    for key in ('parent_binder_target_iptm','fresh_binder_target_iptm'):
        value=result.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError('Invalid ArcRefine native metric: '+key)
        metrics['arcrefine_'+key]=float(value)
    return {'schema':'trex.arcrefine-output.v1','sequence':child,
        'parent_ref':request['parent_ref'],'parent_pdb_sha256':request['parent_pdb_sha256'],
        'prediction_chain_map':expected,'prediction_path':str(pose),'prediction_sha256':file_sha256(pose),
        'native_result_path':str(directory/'result.json'),'native_result_sha256':file_sha256(directory/'result.json'),
        'native_metrics':metrics,'canonical_credit':'pending separate canonical evaluation',
        'experimental_endpoints':'unmeasured'}


def canonical_pose(directory: Path, request: dict, destination: Path) -> dict:
    """Re-label exact chain identities and parent residue numbering, without fitting."""
    from copy import deepcopy
    from Bio.PDB import MMCIFParser, PDBIO
    from Bio.PDB.Structure import Structure
    from Bio.PDB.Model import Model
    parsed = read_official_output(directory, request)
    config=request['official_config']
    parent=Path(config['targets'][0]['template_pdb'])
    if file_sha256(parent)!=request['parent_pdb_sha256']:
        raise ValueError('ArcRefine parent changed before output conversion')
    parent_chains=read_chains(parent)
    source=MMCIFParser(QUIET=True).get_structure('native',parsed['prediction_path'])[0]
    structure=Structure('canonical_input');model=Model(0);structure.add(model)
    mapping=parsed['prediction_chain_map']
    for chain_name in source.child_dict:
        chain=deepcopy(source[chain_name])
        chain.detach_parent()
        chain.id=request['binder_chain'] if mapping[chain_name]=='binder' else mapping[chain_name]
        residues=list(chain)
        rows=parent_chains[chain.id]
        if len(residues)!=len(rows):raise ValueError('ArcRefine output residue count changed')
        # Detach/re-add to avoid transient residue-ID collisions.
        for residue in residues:chain.detach_child(residue.id)
        for residue,row in zip(residues,rows,strict=True):
            residue.id=(' ',row.number,row.icode or ' ')
            chain.add(residue)
        model.add(chain)
    writer=PDBIO();writer.set_structure(structure);writer.save(str(destination))
    written=read_chains(destination)
    expected={t['id']:t['sequence'] for t in config['targets']}
    expected[request['binder_chain']]=parsed['sequence']
    if {k:sequence(v) for k,v in written.items()}!=expected:
        raise ValueError('ArcRefine normalized pose sequence mismatch')
    return {**parsed,'canonical_pose_path':str(destination),'canonical_pose_sha256':file_sha256(destination)}
