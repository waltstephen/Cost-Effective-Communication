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


def test_hierarchical_round_budget():
    b = BudgetTracker(total=1000, b_hard=300)
    # Round 0 of 4: remaining=1000, remaining_rounds=4 -> B_round=250 < b_hard=300 -> 250
    assert b.round_budget(0, max_rounds=4) == 250
    # Spend 100 in round 0 -> remaining=900, round 1 of 4 -> remaining_rounds=3 -> B_round=300
    b.charge("a", 100, round_idx=0)
    b.record_round_cost(100)
    assert b.round_budget(1, max_rounds=4) == 300
    # Spend 0 in round 1 -> remaining=900, round 2 of 4 -> B_round=450 capped by b_hard=300
    assert b.round_budget(2, max_rounds=4) == 300
    # Override b_hard=None returns uncapped B_round=450 (using a fresh tracker without default b_hard)
    b2 = BudgetTracker(total=900)
    assert b2.round_budget(2, max_rounds=4) == 450
    assert b.round_budget(2, max_rounds=4, b_hard=200) == 200
