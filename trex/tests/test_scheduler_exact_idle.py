"""Idle is charged from the process exit time, not from the next observation."""
import pytest

from trex.execution.scheduler_accounting import SchedulerMeter, read_observations

T0 = 1_000_000.0
BARRIER = {"evaluator_health": "healthy", "blocks_planning": False}


class _Proc:
    def __init__(self, ended_at=None):
        self._trex_completed_at = ended_at

    def poll(self):
        return None if self._trex_completed_at is None else 0


class _Slot:
    def __init__(self, proc=None, launched_at=0.0):
        self.proc, self.launched_at = proc, launched_at

    @property
    def busy(self):
        return self.proc is not None


def _observe(meter, slots, now, activity=None):
    meter.observe(slots, barrier=BARRIER, ready_L=0, pending_generation=0, now=now, activity=activity)


def test_worker_finishing_during_an_llm_call_is_idle_from_its_exit(tmp_path):
    running = _Proc()
    finishing = _Proc()
    slots = [_Slot(running, T0 - 50), _Slot(finishing, T0 - 50)]
    meter = SchedulerMeter(tmp_path)
    _observe(meter, slots, T0, activity="awaiting_llm")     # blocking call starts; nothing free
    finishing._trex_completed_at = T0 + 600                   # exits 10 min into the call
    _observe(meter, slots, T0 + 3600)                          # call returns; worker not reaped yet
    observed = read_observations(tmp_path)
    assert observed["allocated_observed_gpu_h"] == pytest.approx(2.0)
    assert observed["idle_by_cause_gpu_h"] == {"awaiting_llm": pytest.approx(3000 / 3600)}
    [interval] = observed["all_intervals"]
    assert interval["idle_cause"] == "awaiting_llm" and interval["idle_gpu_h"] == pytest.approx(3000 / 3600)


def test_idle_ends_when_the_next_launch_starts(tmp_path):
    first = _Proc()
    slot = _Slot(first, T0 - 10)
    meter = SchedulerMeter(tmp_path)
    _observe(meter, [slot], T0)
    first._trex_completed_at = T0 + 200
    slot.proc, slot.launched_at = _Proc(), T0 + 500            # reaped and relaunched in the same interval
    _observe(meter, [slot], T0 + 1000)
    observed = read_observations(tmp_path)
    assert observed["idle_by_cause_gpu_h"] == {"no_eligible_work": pytest.approx(300 / 3600)}


def test_without_process_timing_a_worker_is_busy_until_observed_free(tmp_path):
    proc = _Proc()
    slot = _Slot(proc, T0 - 10)
    meter = SchedulerMeter(tmp_path)
    _observe(meter, [slot], T0)
    proc._trex_completed_at = float("nan")                     # exit time unknown
    _observe(meter, [slot], T0 + 100)
    slot.proc = None
    _observe(meter, [slot], T0 + 200)
    observed = read_observations(tmp_path)
    first, second = observed["all_intervals"]
    assert first["idle_gpu_h"] == 0 and first["idle_cause"] is None
    assert second["idle_gpu_h"] == pytest.approx(100 / 3600)
