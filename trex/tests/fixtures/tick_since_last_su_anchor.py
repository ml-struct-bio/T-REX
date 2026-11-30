"""Fixtures and helpers that ``test_tick_since_last_su_anchor.py`` shares with other test modules."""

from unittest.mock import patch
from trex.archive import Archive
from trex.live_tick import LiveTickConfig
from trex.tests.fixtures.evidence_quality import _record_evidence_tick as run_live_tick
from trex.output_identity import prepare_archive_results
from trex.tests.fixtures.provided_clusters import provided_clustering
from trex.schemas import EvidenceSummary, TargetConstraint
from trex.tests.fixtures.live_tick import _canonical_refilter, _planner_ok, _sup_ok, STRUCTURAL_PAIR


TARGET = TargetConstraint(target_id="t1", target_class="test")


class _Run:
    """One archive; ``rekey`` maps result_id -> the SU key the current clustering assigns."""

    def __init__(self, root):
        self.arc = Archive(root)
        self.rekey: dict[str, str] = {}
        self.evidence: list[EvidenceSummary] = []

    def add(self, rid, su, *, gpu_h=.25, tick="tick001"):
        self.arc.append(_canonical_refilter(rid, su_bin=su, gpu_h=gpu_h, tick=tick))

    @patch.dict("os.environ", STRUCTURAL_PAIR)
    def tick(self, number, *, inflight=0.):
        def prepared(records, root):
            rows = prepare_archive_results(records, root)
            for row in rows:
                if row.result_id in self.rekey:
                    row.bins["foldseek_su"] = self.rekey[row.result_id]
            return rows

        with patch("trex.live_tick.prepare_archive_results", prepared),\
             patch("trex.live_tick.cluster_evidence_results", side_effect=provided_clustering),\
             patch("trex.live_tick.call_planner", return_value=_planner_ok()),\
             patch("trex.live_tick.call_supervisor", return_value=_sup_ok()):
            run_live_tick(self.arc, TARGET, tick_id=f"tick{number:03d}", tick_id_int=number,
                          elapsed_wall_h=float(number), remaining_wall_h=48., cfg=LiveTickConfig(),
                          inflight_gpu_h=inflight)
        self.evidence.append(list(self.arc.iter_records(EvidenceSummary))[-1])
        return self.evidence[-1]

    def ticks(self):
        return [e.ticks_since_last_su for e in self.evidence]

    def gpu_h(self):
        return [e.gpu_h_since_last_su for e in self.evidence]
