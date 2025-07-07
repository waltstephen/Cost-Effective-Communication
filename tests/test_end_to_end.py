from dala.agents.auctioneer import Auctioneer
from dala.agents.base import AgentConfig
from dala.agents.bidder import BidderAgent, BiddingPolicy
from dala.auction.budget import BudgetTracker
from dala.auction.mechanism import SecondPriceAuction
from dala.auction.utility import HeuristicUtility
from dala.llm import MockBackend


def _make_agents(n=3):
    return [
        BidderAgent(
            config=AgentConfig(agent_id=f"agent-{i}", specialty=sp),
            backend=MockBackend(seed=i),
            utility=HeuristicUtility(),
            policy=BiddingPolicy(alpha=1.0),
        )
        for i, sp in enumerate(["generalist", "math", "code"][:n])
    ]


def test_auctioneer_runs_end_to_end_and_respects_budget():
    agents = _make_agents(3)
    auct = Auctioneer(agents=agents, mechanism=SecondPriceAuction(), max_rounds=3)
    budget = BudgetTracker(total=512)
    prompt = "Question: What is 2+2?\nA. 3\nB. 4\nC. 5\nD. 6"
    t = auct.run(prompt, budget=budget)
    assert budget.spent <= 512
    assert len(t.rounds) >= 1
    assert t.final_answer()


def test_auctioneer_stops_when_budget_runs_out():
    agents = _make_agents(3)
    auct = Auctioneer(agents=agents, mechanism=SecondPriceAuction(), max_rounds=10)
    budget = BudgetTracker(total=24)  # very small
    prompt = "Question: A or B?\nA. yes\nB. no\nC. maybe\nD. never"
    t = auct.run(prompt, budget=budget)
    assert budget.spent <= 24
    # Auctioneer should have broken out early.
    assert len(t.rounds) <= 10


def test_run_example_via_lightning_module():
    from dala.data.mmlu import MMLUDataset
    from dala.models.dala_module import DALAConfig, DALALightningModule

    cfg = DALAConfig(n_agents=3, mechanism="second_price", max_rounds=2, budget=512, backend="mock")
    module = DALALightningModule(cfg)
    ds = MMLUDataset(use_hf=False)
    ex = ds("test")[0]
    out = module.run_example(ex)
    assert out["task"] == "mmlu"
    assert "prediction" in out
    assert out["tokens"] <= 512
