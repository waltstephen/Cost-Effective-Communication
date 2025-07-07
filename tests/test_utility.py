from dala.auction.utility import EntropyUtility, HeuristicUtility, LogprobUtility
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
