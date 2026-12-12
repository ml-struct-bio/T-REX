"""Main-loop I/O that grows with the run: per-iteration record copies."""
from trex.llm.context_health import ContextHealthGuard


def test_the_context_guard_reads_call_records_without_copying_them():
    guard = ContextHealthGuard.__new__(ContextHealthGuard)
    guard.enabled, guard.threshold, guard.seen, guard.failures = True, 3, set(), {}
    calls = []

    class Archive:
        def iter_records(self, cls, *, copy_records=True):
            calls.append(copy_records)
            return iter(())
    guard.check(Archive())
    guard.check(Archive())
    assert calls == [False, False]
