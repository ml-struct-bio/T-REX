"""Small fixtures that build work records and a running-pool snapshot."""
from dataclasses import replace
from types import SimpleNamespace
from trex.schemas import ActionCandidate


def with_current_work(execution, counts):
    out = dict(execution or {})
    entries = []
    for family, row in counts.items():
        for status in ("running", "queued"):
            for i in range(row.get(status, 0)):
                entries.append({"candidate_id": f"fixture:{family}:{status}:{i}",
                                "family": family, "current_status": status,
                                "requested_config": {}})
    out["work_records"] = {"entries": entries, "current_observed_at": 100.}
    return out


def snapshots():
    first = ActionCandidate('R1', [], None, 'rfd4_proteina', {'num_samples': 8})
    second = ActionCandidate('C1', [], None, 'complexa_beam', {'beam_width': 4})
    waiting = replace(second, candidate_id='C2', config_delta={'beam_width': 8})
    pool = [SimpleNamespace(busy=True, cand=first, gpu_id='0', launched_at=100.,
                archived_elapsed_gpu_h=.05, final_elapsed_gpu_h=None),
            SimpleNamespace(busy=True, cand=second, gpu_id='1', launched_at=100.,
                archived_elapsed_gpu_h=.10, final_elapsed_gpu_h=None),
            SimpleNamespace(busy=False, cand=None, gpu_id='2', launched_at=0.)]
    candidates = {c.candidate_id: c for c in (first, second, waiting)}
    return pool, ['R1', 'C2'], candidates
