import pytest
import torch

from dala.auction.utility import (
    TIER_FULL,
    TIER_KEYWORDS,
    TIER_SILENCE,
    TIER_SUMMARY,
    EntropyUtility,
    HeuristicUtility,
    LogprobUtility,
    MessageValueNetwork,
    TieredMessageFormatter,
    compute_value_density,
)
from dala.llm.base import LLMResponse, Message


def _resp(text="hello world foo bar", lp=-0.2):
    return LLMResponse(text=text, prompt_tokens=10, completion_tokens=4, logprob=lp)


def test_logprob_utility_monotonic():
    u = LogprobUtility()
    assert u.estimate(_resp(lp=-5)) < u.estimate(_resp(lp=0))


def test_entropy_utility_bounded():
    u = EntropyUtility()
    v = u.estimate(_resp(lp=-1))
    assert 0.0 <= v <= 1.0


def test_heuristic_utility_penalises_empty():
    u = HeuristicUtility()
    assert u.estimate(_resp(text="")) == 0.0


def test_heuristic_utility_uses_history_for_novelty():
    u = HeuristicUtility(novelty_weight=1.0)
    history = [Message(role="user", content="hello world foo bar")]
    assert u.estimate(_resp(text="hello world foo bar"), history=history) < u.estimate(
        _resp(text="totally new different tokens"), history=history
    )


def test_message_value_network_forward_and_grad():
    net = MessageValueNetwork(vocab_size=256, embed_dim=16, hidden_dim=16)
    val = net("The answer is 42 because 6 * 7 = 42.", "Question: What is 6 * 7?")
    assert val.ndim == 0
    loss = (val - 1.0) ** 2
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert len(grads) > 0
    # Also works via UtilityEstimator.estimate()
    est = net.estimate(_resp(text="The answer is 42"), history=[Message(role="user", content="What is 6*7?")])
    assert isinstance(est, float)


def test_compute_value_density_and_bids():
    # Values [1.0, 3.0] -> mean=2.0, std=1.0 -> z-scores [-1.0, +1.0]
    # Lengths [2, 4] -> rho = [-0.5, 0.25], bids = [0.0, 0.25]
    densities, bids = compute_value_density([1.0, 3.0], [2, 4], eps=0.0)
    assert densities[0] == pytest.approx(-0.5)
    assert densities[1] == pytest.approx(0.25)
    assert bids[0] == pytest.approx(0.0)
    assert bids[1] == pytest.approx(0.25)


def test_tiered_message_formatter_all_tiers():
    fmt = TieredMessageFormatter(
        tau_full=0.1,
        tau_summary=0.05,
        tau_keywords=0.01,
        summary_max_words=5,
        keywords_max_words=3,
    )
    msg = "One two three four five six seven eight"

    out_full, t_full = fmt.format_message(msg, rho=0.2)
    assert t_full == TIER_FULL and out_full == msg

    out_sum, t_sum = fmt.format_message(msg, rho=0.06)
    assert t_sum == TIER_SUMMARY and len(out_sum.split()) == 5

    out_kw, t_kw = fmt.format_message(msg, rho=0.02)
    assert t_kw == TIER_KEYWORDS and len(out_kw.split()) == 3

    out_sil, t_sil = fmt.format_message(msg, rho=0.001)
    assert t_sil == TIER_SILENCE and out_sil == ""
