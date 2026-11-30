"""A minimal valid Planner reply for tests whose subject is not the cards themselves.

Every Planner reply carries one to four cards (``planner.MIN_PLANNER_CARDS``); an
empty or abstaining reply is rejected. Tests that exercise input delivery, lookups,
diagnostics or stop feedback use this one-card reply in place of the old
``'abstain': True, 'cards': []`` fixture.

The card is valid for any evidence or campaign context: ``structural_improvement``
needs no requested observation and no comparison ref, it cites only the
always-allowed ``evidence`` root, and ``complexa_beam`` is a registered family
(the card of ``test_planner_parsing._valid_card`` with a citable reference).
"""


def planner_card():
    return {'description': 'Evidence supports a testable sampling comparison; choose the next '
                           'method using observed quality and cost.',
            'intent': 'structural_improvement', 'evidence_refs': ['evidence'],
            'proposals': [{'method_family': 'complexa_beam', 'config_delta': {}}],
            'comparison_refs': [], 'requested_observations': []}


def planner_reply(**fields):
    """A Planner reply with exactly one valid card.

    ``fields`` keep the caller's top-level values (rationale, confidence,
    reference_view_id, ...); ``abstain`` is always false and ``cards`` one card.
    """
    reply = {'confidence': 0.7, 'rationale': 'Offline fixture', **fields}
    reply.update(abstain=False, cards=[planner_card()])
    return reply
