"""Tests for TokenImportanceActor, StateCritic, MAPPOTrainer, and DALALightningModule training."""
import pytest
import torch

from dala.auction.utility import MessageValueNetwork
from dala.data.mmlu import MMLUDataset
from dala.models.dala_module import DALAConfig, DALALightningModule
from dala.models.mappo import (
    MAPPOConfig,
    MAPPOTrainer,
    StateCritic,
    TokenImportanceActor,
    Transition,
    compute_gae,
    compute_immediate_reward,
)


def test_token_importance_actor_annotation_and_logprob():
    torch.manual_seed(0)
    actor = TokenImportanceActor(vocab_size=256, embed_dim=16, hidden_dim=16)
    obs = "Question: What is 2 + 2?"
    sample = actor.sample(obs, deterministic=False)

    assert len(sample.tokens) == len(obs.split())
    assert sample.weights.shape == (len(sample.tokens),)
    assert torch.all((sample.weights > 0.0) & (sample.weights < 1.0))
    assert "[" in sample.annotated_prompt and "]" in sample.annotated_prompt
    assert "importance weight" in sample.annotated_prompt

    lp2, ent2 = actor.evaluate_actions(obs, sample.action)
    assert lp2.item() == pytest.approx(sample.log_prob.item(), rel=1e-5, abs=1e-5)
    assert ent2.item() == pytest.approx(sample.entropy.item(), rel=1e-5, abs=1e-5)


def test_immediate_reward_and_gae():
    r_win = compute_immediate_reward(delta_task=1.0, vcg_payment=2.0, is_winner=True, alpha_task=1.0, beta_cost=0.1)
    r_lose = compute_immediate_reward(delta_task=1.0, vcg_payment=2.0, is_winner=False, alpha_task=1.0, beta_cost=0.1)
    assert r_win == pytest.approx(0.8)
    assert r_lose == pytest.approx(1.0)

    rets, advs = compute_gae([1.0, 0.5], [0.2, 0.1], gamma=0.9, gae_lambda=0.95)
    assert len(rets) == 2 and len(advs) == 2
    assert rets[0] > rets[1]


def test_mappo_loss_and_gradient_flow():
    torch.manual_seed(1)
    actor = TokenImportanceActor(vocab_size=256, embed_dim=16, hidden_dim=16)
    critic = StateCritic(vocab_size=256, embed_dim=16, hidden_dim=16)
    msg_net = MessageValueNetwork(vocab_size=256, embed_dim=16, hidden_dim=16)
    trainer = MAPPOTrainer(MAPPOConfig())

    obs_list = ["What is 2 + 2?", "Confirm the sum of 2 and 2."]
    transitions = []
    for idx, obs in enumerate(obs_list):
        with torch.no_grad():
            samp = actor.sample(obs)
            val = float(critic(obs).item())
        transitions.append(
            Transition(
                agent_id="agent-0",
                observation=obs,
                action=samp.action.detach(),
                old_log_prob=float(samp.log_prob.item()),
                old_value=val,
                message="Answer: B",
                is_winner=(idx == 0),
                vcg_payment=0.5 if idx == 0 else 0.0,
                reward=1.0 if idx == 0 else 0.2,
                ret=1.1 if idx == 0 else 0.2,
                advantage=0.6 if idx == 0 else -0.4,
            )
        )

    bd = trainer.compute_losses(actor, critic, msg_net, transitions)
    bd.total_loss.backward()

    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in actor.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in msg_net.parameters())


def test_dala_lightning_module_training_step_end_to_end():
    torch.manual_seed(0)
    cfg = DALAConfig(
        n_agents=3,
        mechanism="combinatorial_vcg",
        max_rounds=2,
        budget=512,
        b_hard=128,
        backend="mock",
        embed_dim=16,
        hidden_dim=16,
        vocab_size=256,
    )
    module = DALALightningModule(cfg)
    ds = MMLUDataset(use_hf=False)
    batch = [ds("train")[0], ds("train")[1]]

    opt = module.configure_optimizers()
    opt.zero_grad()
    loss = module.training_step(batch, batch_idx=0)
    assert torch.isfinite(loss)
    loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in module.parameters()
    )
    assert has_grad
    opt.step()
