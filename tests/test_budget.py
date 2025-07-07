from dala.auction.budget import BudgetExhausted, BudgetTracker


def test_charge_and_snapshot():
    b = BudgetTracker(total=100)
    b.charge("a", 30, round_idx=0)
    b.charge("b", 40, round_idx=0)
    assert b.spent == 70
    assert b.per_agent == {"a": 30, "b": 40}
    snap = b.snapshot()
    assert snap["remaining"] == 30


def test_budget_exhaustion():
    b = BudgetTracker(total=50)
    b.charge("a", 40)
    assert not b.try_charge("a", 20)
    assert b.spent == 40
    try:
        b.charge("a", 20)
    except BudgetExhausted:
        pass
    else:
        raise AssertionError("expected BudgetExhausted")


def test_reset():
    b = BudgetTracker(total=10)
    b.charge("a", 5)
    b.reset()
    assert b.spent == 0 and not b.per_agent and not b.history
