"""Fixtures and helpers that ``test_export_best_n.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ResultRecord


def _rec(rid, pdb, *, fam='complexa_beam', plddt=94.0, ipae=0.15, rmsd=1.0, ok=True, fs='FS_a', canonical=None, source=None) -> ResultRecord:
    """``canonical``: an observation profile; the row is then that profile's complete canonical L
    (structure_refilter) scoring the design ``source``."""
    metrics = {'pLDDT': plddt, 'iPAE': ipae, 'binder_scRMSD': rmsd}
    bins = {'foldseek_su': fs}
    parents = []
    if canonical is not None:
        from trex.success_criteria import is_strict_success
        fam = 'structure_refilter'
        bins.update(observation_profile=canonical, evaluation_status='complete', canonical_primary='true',
                    canonical_evaluation_class='strict' if is_strict_success(metrics) else 'valid_nonstrict',
                    refilter_role='canonical_score_conversion', **({'refilter_source': source} if source else {}))
        parents = [f'chain_{rid}', source] if source else []
    return ResultRecord(result_id=rid, parent_ids=parents, target_id='02_PDL1', method_family=fam,  metrics=metrics,   gpu_h=0.1, exit_status='ok' if ok else 'timeout', bins=bins, artifacts={'pdb_path': str(pdb)} if pdb else {})


CAMPAIGN_PROFILE = 'canonical_af2_binder_aligned'  # structural_campaign_profile's observation


def _scored(rid, pdb, *, fam='complexa_beam', **kwargs):
    """A ``fam`` design and its complete canonical L row ``rid`` (the campaign's export candidate)."""
    generator = ResultRecord(result_id=f'{rid}_design', parent_ids=[], target_id='02_PDL1', method_family=fam, metrics={},
                             gpu_h=0.1, exit_status='ok', bins={})
    return [generator, _rec(rid, pdb, canonical=CAMPAIGN_PROFILE, source=generator.result_id, **kwargs)]


def _mk_pdb(p):
    p.write_text('ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n')
    return p


AA3 = {'G': 'GLY', 'S': 'SER', 'A': 'ALA', 'L': 'LEU', 'W': 'TRP', 'M': 'MET', 'K': 'LYS', 'E': 'GLU', 'I': 'ILE', 'V': 'VAL', 'D': 'ASP', 'F': 'PHE'}


def _complex_pdb(path, chains):
    (lines, serial) = ([], 0)
    for (chain, sequence) in chains.items():
        for (index, aa) in enumerate(sequence, 1):
            serial += 1
            lines.append(f'ATOM  {serial:5d}  CA  {AA3[aa]} {chain}{index:4d}    {float(serial):8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C')
    path.write_text('\n'.join(lines) + '\nEND\n')
    return path
