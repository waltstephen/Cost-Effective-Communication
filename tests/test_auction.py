import pytest

from dala.auction.mechanism import (
    Bid,
    CombinatorialVCGAuction,
    FirstPriceAuction,
    SecondPriceAuction,
    SoftmaxAuction,
)


def _bid(agent_id, value, utility=0.5, text="hello", p=10, c=5):
    return Bid(
        agent_id=agent_id,
        value=value,
        utility=utility,
        message=text,
        prompt_tokens=p,
        completion_tokens=c,
    )


def test_first_price_winner_and_clearing():
    bids = [_bid("a", 10), _bid("b", 3), _bid("c", 7)]
    r = FirstPriceAuction().run(bids, top_k=1)
    assert r.winner_ids() == ["a"]
    assert r.clearing_price == 10


def test_second_price_clearing_is_runner_up():
    bids = [_bid("a", 10), _bid("b", 3), _bid("c", 7)]
    r = SecondPriceAuction().run(bids, top_k=1)
    assert r.winner_ids() == ["a"]
    assert r.clearing_price == 7


def test_empty_message_is_ignored():
    bids = [_bid("a", 10, text=""), _bid("b", 5)]
    r = FirstPriceAuction().run(bids)
    assert r.winner_ids() == ["b"]


def test_reserve_price_blocks_all():
    bids = [_bid("a", 1), _bid("b", 2)]
    r = FirstPriceAuction(reserve_price=10).run(bids)
    assert r.winners == []


def test_top_k():
    bids = [_bid("a", 10), _bid("b", 9), _bid("c", 8), _bid("d", 1)]
    r = FirstPriceAuction().run(bids, top_k=2)
    assert r.winner_ids() == ["a", "b"]


def test_softmax_is_deterministic_with_seed():
    bids = [_bid("a", 10), _bid("b", 5), _bid("c", 1)]
    r1 = SoftmaxAuction(temperature=1.0, seed=42).run(bids)
    r2 = SoftmaxAuction(temperature=1.0, seed=42).run(bids)
    assert r1.winner_ids() == r2.winner_ids()


def test_combinatorial_vcg_knapsack_wdp_and_payments():
    # Budget B_max = 10:
    # a: len=6, bid=10
    # b: len=5, bid=8
    # c: len=5, bid=7
    # Optimal subset W_t = {b, c} (total len=10, value=15) over {a} (len=6, value=10).
    # Without b: optimal is {a} (value=10). V(W_t \ {b}) = 7 -> p_b = 10 - 7 = 3.
    # Without c: optimal is {a} (value=10). V(W_t \ {c}) = 8 -> p_c = 10 - 8 = 2.
    # Non-winner a pays 0.
    bids = [
        _bid("a", 10.0, text="one two three four five six", c=6),
        _bid("b", 8.0, text="one two three four five", c=5),
        _bid("c", 7.0, text="one two three four five", c=5),
    ]
    res = CombinatorialVCGAuction().run(bids, budget=10)
    assert set(res.winner_ids()) == {"b", "c"}
    assert res.payment_for("b") == pytest.approx(3.0)
    assert res.payment_for("c") == pytest.approx(2.0)
    assert res.payment_for("a") == pytest.approx(0.0)
    assert res.clearing_price == pytest.approx(5.0)


def test_combinatorial_vcg_filters_over_budget_and_nonpositive_bids():
    bids = [
        _bid("too_long", 100.0, text="long message", c=20),
        _bid("zero_bid", 0.0, text="silent", c=2),
        _bid("ok", 4.0, text="concise", c=3),
    ]
    res = CombinatorialVCGAuction().run(bids, budget=10)
    assert res.winner_ids() == ["ok"]
    assert res.payment_for("ok") == pytest.approx(0.0)
    assert res.payment_for("too_long") == pytest.approx(0.0)
