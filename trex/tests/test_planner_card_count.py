"""Every Planner reply must carry one to four cards; an empty or abstaining reply is rejected."""
from trex import planner
from trex.campaign_contract import isolate_cards


def _reply(cards, abstain=False):
    return {"abstain": abstain, "state_label": "exploring", "cards": cards, "rationale": "r"}


def test_empty_card_list_is_rejected():
    ok, why = planner._validate_schema_impl(_reply([]))
    assert not ok and why.startswith("no_cards")


def test_abstaining_reply_is_rejected():
    ok, why = planner._validate_schema_impl(_reply([], abstain=True))
    assert not ok and why.startswith("abstain_not_allowed")


def test_more_than_four_cards_is_rejected():
    ok, why = planner._validate_schema_impl(_reply([{}] * (planner.MAX_PLANNER_CARDS + 1)))
    assert not ok and why.startswith("too_many_cards")


def test_card_isolation_never_leaves_an_empty_reply():
    def validate(obj):
        if not obj["cards"]:
            return False, "no_cards: propose 1-4 cards"
        return (False, "card[0]:bad") if any(card.get("bad") for card in obj["cards"]) else (True, "")

    assert isolate_cards(_reply([{"bad": True}]), validate) is None
    kept, rejected = isolate_cards(_reply([{"bad": True}, {"ok": True}]), validate)
    assert kept["cards"] == [{"ok": True}] and [r["index"] for r in rejected] == [0]
