"""Fixtures and helpers that ``test_launch_exact_attribution.py`` shares with other test modules."""

from dataclasses import replace
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, SupervisorDecision


def _case(kind):
    candidate = ActionCandidate("C1", [], None, "rfd4_proteina", {})
    original = LaunchDecision("L-original", "selection-round", "C1", 'selected',
                              "explore", "Original selection")
    dispatch = DispatchRecord("D1", "later-dispatch-round", "C1", "started",
                              launch_id=original.launch_id, method_family=candidate.method_family)
    later = replace(original, launch_id="L-later", tick_id="later-selection", mode="exploit")
    launches = [original, later]
    if kind == "exact":
        pass
    elif kind == "missing":
        dispatch = replace(dispatch, launch_id=None)
    elif kind == "empty":
        dispatch = replace(dispatch, launch_id="")
    elif kind == "unknown":
        dispatch = replace(dispatch, launch_id="L-unknown")
    elif kind == "foreign":
        foreign = replace(later, launch_id="L-foreign", candidate_id="C2")
        launches.append(foreign)
        dispatch = replace(dispatch, launch_id=foreign.launch_id)
    elif kind == "rejected":
        launches[0] = replace(original, status="rejected")
    elif kind == "duplicate":
        launches.append(replace(original, mode="rescue"))
    elif kind == "duplicate_same_row":
        launches.append(original)
    elif kind == "duplicate_rejected":
        launches.append(replace(original, status="rejected"))
    elif kind == "absent_launches":
        launches = []
    elif kind == "same_selection_round":
        dispatch = replace(dispatch, tick_id=original.tick_id)
    else:
        raise AssertionError(kind)
    supervisor = SupervisorDecision("selection-round", {"explore": 1.0}, [],
                                    [], False, "Existing selection")
    return candidate, launches, dispatch, supervisor


BAD_LINKS = ["missing", "empty", "unknown", "foreign", "rejected",
             "duplicate", "duplicate_same_row", "duplicate_rejected", "absent_launches"]
