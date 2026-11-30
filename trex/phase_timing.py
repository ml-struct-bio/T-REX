"""Wall-clock anchor and monotonic stage durations for controller diagnostics."""
import time


class PhaseTiming:
    def __init__(self):
        self.started_at = time.time()
        self._last = time.perf_counter()
        self.durations = {}

    def mark(self, stage):
        now = time.perf_counter()
        self.durations[stage] = now - self._last
        self._last = now

    def document(self):
        return {"started_at": self.started_at,
                "stages": [{"name": name, "duration_s": value} for name, value in self.durations.items()]}
