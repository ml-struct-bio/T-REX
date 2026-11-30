"""Native launch errors shared with the dispatch queue."""
from __future__ import annotations


class PermanentDispatchSkip(RuntimeError):
    """This dispatch attempt cannot start and must not be retried."""


class PrelaunchFailure(PermanentDispatchSkip):
    """Preparation failed before process creation; close this unstarted attempt."""
