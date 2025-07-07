from dala.auction.mechanism import (
    Bid,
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
