"""Top-level Lightning module implementing the DALA pipeline (AAAI 2026).

Wires together:
* :class:`TokenImportanceActor` — per-agent continuous-action prompt annotator
* :class:`StateCritic` — per-agent state value network ``V_{theta_i}(o_i^(t))``
* :class:`MessageValueNetwork` — per-agent message-conditioned value network
* :class:`CombinatorialVCGAuction` — 0/1 Knapsack WDP + exact VCG payments
* :class:`TieredMessageFormatter` — Full / Summary / Keywords / Silence tiers
* :class:`MAPPOTrainer` — Eq. 7-12 clipped policy, clipped VF, entropy, and
  message value TD/MSE losses driven by Eq. 11 immediate rewards.

Legacy mechanisms (``first_price``, ``second_price``, ``softmax``) and scalar
``alpha`` bidding policies remain supported for backward compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn

from dala.agents.auctioneer import Auctioneer, DialogueTranscript
from dala.agents.base import AgentConfig
from dala.agents.bidder import BidderAgent, BiddingPolicy
from dala.auction.budget import BudgetTracker
from dala.auction.mechanism import (
    AuctionMechanism,
    CombinatorialVCGAuction,
    FirstPriceAuction,
    SecondPriceAuction,
    SoftmaxAuction,
)
from dala.auction.utility import (
    HeuristicUtility,
    MessageValueNetwork,
    TieredMessageFormatter,
)
from dala.data.datamodule import Example
from dala.llm import get_backend
from dala.metrics.accuracy import TaskAccuracy
from dala.metrics.cost import CostEfficiency, TokenCost
from dala.models.mappo import (
    MAPPOConfig,
    MAPPOTrainer,
    StateCritic,
    TokenImportanceActor,
    Transition,
    compute_gae,
    compute_immediate_reward,
)
from dala.prompts import get_prompt
from dala.utils.answer_parsing import (
    extract_code_block,
    parse_mcq_answer,
    parse_numeric_answer,
)


def _build_mechanism(name: str, **kw) -> AuctionMechanism:
    name = name.lower()
    if name in ("combinatorial_vcg", "vcg", "dala"):
        return CombinatorialVCGAuction(**kw)
    if name in ("first", "first_price"):
        return FirstPriceAuction(**kw)
    if name in ("second", "second_price", "vickrey"):
        return SecondPriceAuction(**kw)
    if name == "softmax":
        return SoftmaxAuction(**kw)
    raise ValueError(f"unknown mechanism {name}")


@dataclass
class DALAConfig:
    n_agents: int = 3
    mechanism: str = "combinatorial_vcg"
    max_rounds: int = 3
    top_k: int = 1
    budget: int = 1024
    b_hard: Optional[int] = 256
    backend: str = "mock"
    backend_kwargs: dict = field(default_factory=dict)
    alpha_init: float = 1.0
    lr: float = 3e-4
    specialties: Optional[List[str]] = None
    # DALA value-density + tiered content strategy parameters
    use_value_density: bool = True
    use_tiered_formatting: bool = True
    use_secondary_prompt: bool = False
    tau_full: float = 0.05
    tau_summary: float = 0.02
    tau_keywords: float = 0.005
    # Neural architecture hyperparameters (lightweight CPU-friendly defaults)
    vocab_size: int = 4096
    embed_dim: int = 64
    hidden_dim: int = 64
    max_token_len: int = 128
    # MAPPO hyperparameters (Eq. 7-12)
    alpha_task: float = 1.0
    beta_cost: float = 0.1
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    msg_val_coef: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95


class DALALightningModule(pl.LightningModule):
    def __init__(self, cfg: DALAConfig):
        super().__init__()
        self.save_hyperparameters(cfg.__dict__)
        self.cfg = cfg

        # Legacy bidding-policy alphas kept for backward compatibility.
        self.alpha = nn.Parameter(torch.full((cfg.n_agents,), cfg.alpha_init))

        # Paper-aligned per-agent neural components.
        self.actors = nn.ModuleList(
            [
                TokenImportanceActor(
                    vocab_size=cfg.vocab_size,
                    embed_dim=cfg.embed_dim,
                    hidden_dim=cfg.hidden_dim,
                    max_len=cfg.max_token_len,
                )
                for _ in range(cfg.n_agents)
            ]
        )
        self.critics = nn.ModuleList(
            [
                StateCritic(
                    vocab_size=cfg.vocab_size,
                    embed_dim=cfg.embed_dim,
                    hidden_dim=cfg.hidden_dim,
                    max_len=cfg.max_token_len,
                )
                for _ in range(cfg.n_agents)
            ]
        )
        self.msg_value_nets = nn.ModuleList(
            [
                MessageValueNetwork(
                    vocab_size=cfg.vocab_size,
                    embed_dim=cfg.embed_dim,
                    hidden_dim=cfg.hidden_dim,
                    max_len=cfg.max_token_len,
                )
                for _ in range(cfg.n_agents)
            ]
        )

        self.mappo = MAPPOTrainer(
            MAPPOConfig(
                clip_eps=cfg.clip_eps,
                vf_coef=cfg.vf_coef,
                ent_coef=cfg.ent_coef,
                msg_val_coef=cfg.msg_val_coef,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                alpha_task=cfg.alpha_task,
                beta_cost=cfg.beta_cost,
            )
        )

        self._tiered_formatter = (
            TieredMessageFormatter(
                tau_full=cfg.tau_full,
                tau_summary=cfg.tau_summary,
                tau_keywords=cfg.tau_keywords,
            )
            if cfg.use_tiered_formatting
            else None
        )
        self._mechanism = _build_mechanism(cfg.mechanism)
        self._build_agents()

        # Metrics.
        self.val_accuracy = TaskAccuracy()
        self.test_accuracy = TaskAccuracy()
        self.val_cost = TokenCost()
        self.test_cost = TokenCost()
        self.cost_efficiency = CostEfficiency()

    # ------------------------------------------------------------------
    def _build_agents(self) -> None:
        specialties = self.cfg.specialties or ["generalist", "math", "code"][: self.cfg.n_agents]
        specialties = (specialties * ((self.cfg.n_agents // len(specialties)) + 1))[: self.cfg.n_agents]

        self.agents: List[BidderAgent] = []
        self._agent_index: Dict[str, int] = {}
        for i, sp in enumerate(specialties):
            backend = get_backend(self.cfg.backend, **self.cfg.backend_kwargs)
            agent_id = f"agent-{i}-{sp}"
            cfg = AgentConfig(
                agent_id=agent_id,
                specialty=sp,
                system_prompt=get_prompt(sp),
            )
            policy = BiddingPolicy(alpha=float(self.alpha[i].detach()))
            utility = self.msg_value_nets[i] if self.cfg.use_value_density else HeuristicUtility()
            agent = BidderAgent(
                config=cfg,
                backend=backend,
                utility=utility,
                policy=policy,
                actor=self.actors[i],
                critic=self.critics[i],
            )
            self.agents.append(agent)
            self._agent_index[agent_id] = i

    def _refresh_policy(self) -> None:
        for i, ag in enumerate(self.agents):
            ag.policy.alpha = float(torch.clamp(self.alpha[i], min=1e-3).detach())

    @staticmethod
    def _score_answer(ex: Example, text: str) -> bool:
        if ex.task == "mmlu":
            pred = parse_mcq_answer(text)
            return (pred is not None) and (pred.upper() == ex.answer.upper())
        if ex.task == "gsm8k":
            pred = parse_numeric_answer(text)
            try:
                return pred is not None and float(pred) == float(ex.answer)
            except ValueError:
                return False
        if ex.task == "humaneval":
            code = extract_code_block(text)
            return ("return" in code) and ("def" in ex.prompt)
        return text.strip() == ex.answer.strip()

    # ------------------------------------------------------------------
    def run_example(
        self,
        ex: Example,
        *,
        deterministic: bool = True,
        return_transcript: bool = False,
    ) -> dict:
        self._refresh_policy()
        for a in self.agents:
            a.reset()
        budget = BudgetTracker(total=self.cfg.budget, b_hard=self.cfg.b_hard)
        auct = Auctioneer(
            agents=self.agents,
            mechanism=self._mechanism,
            max_rounds=self.cfg.max_rounds,
            top_k=self.cfg.top_k,
            use_value_density=self.cfg.use_value_density,
            tiered_formatter=self._tiered_formatter if self.cfg.use_value_density else None,
            b_hard=self.cfg.b_hard,
            use_secondary_prompt=self.cfg.use_secondary_prompt,
        )
        transcript = auct.run(ex.prompt, budget=budget, deterministic=deterministic)
        text = transcript.final_answer()
        correct = self._score_answer(ex, text)

        out = {
            "example_id": ex.id,
            "task": ex.task,
            "correct": bool(correct),
            "tokens": budget.spent,
            "rounds": len(transcript.rounds),
            "per_agent_tokens": dict(budget.per_agent),
            "prediction": text,
        }
        if return_transcript:
            out["transcript"] = transcript
        return out

    # ------------------------------------------------------------------
    def _collect_transitions(
        self,
        ex: Example,
        transcript: DialogueTranscript,
        final_correct: bool,
    ) -> Dict[int, List[Transition]]:
        """Build per-agent MAPPO transitions with Eq. 11 rewards and GAE returns."""
        per_agent: Dict[int, List[Transition]] = {i: [] for i in range(self.cfg.n_agents)}
        num_rounds = len(transcript.rounds)
        if num_rounds == 0:
            return per_agent

        prev_score = 0.0
        for r_idx, rlog in enumerate(transcript.rounds):
            winner_ids = set(rlog.result.winner_ids())
            # Task progress Delta_task^(t): incremental correctness at each round
            # (final round carries the terminal task outcome).
            if rlog.result.winners:
                curr_score = float(self._score_answer(ex, rlog.result.winners[0].message))
            elif r_idx == num_rounds - 1:
                curr_score = float(final_correct)
            else:
                curr_score = prev_score
            delta_task = curr_score - prev_score
            prev_score = curr_score

            for bid in rlog.bids:
                ag_idx = self._agent_index.get(bid.agent_id)
                if ag_idx is None or "action" not in bid.meta:
                    continue
                is_win = bid.agent_id in winner_ids
                payment = rlog.result.payment_for(bid.agent_id)
                rew = compute_immediate_reward(
                    delta_task=delta_task,
                    vcg_payment=payment,
                    is_winner=is_win,
                    alpha_task=self.cfg.alpha_task,
                    beta_cost=self.cfg.beta_cost,
                )
                per_agent[ag_idx].append(
                    Transition(
                        agent_id=bid.agent_id,
                        observation=str(bid.meta.get("observation", ex.prompt)),
                        action=bid.meta["action"],
                        old_log_prob=float(bid.meta.get("old_log_prob", 0.0)),
                        old_value=float(bid.meta.get("old_value", 0.0)),
                        message=bid.message,
                        is_winner=is_win,
                        vcg_payment=payment,
                        reward=rew,
                    )
                )

        for ag_idx, traj in per_agent.items():
            if not traj:
                continue
            rets, advs = compute_gae(
                [tr.reward for tr in traj],
                [tr.old_value for tr in traj],
                gamma=self.cfg.gamma,
                gae_lambda=self.cfg.gae_lambda,
            )
            for tr, ret, adv in zip(traj, rets, advs):
                tr.ret = ret
                tr.advantage = adv

        return per_agent

    # ------------------------------------------------------------------
    # Lightning hooks — MAPPO update (Eq. 7-12) over episode rollouts
    def training_step(self, batch, batch_idx):
        all_transitions: Dict[int, List[Transition]] = {i: [] for i in range(self.cfg.n_agents)}
        ep_rewards: List[float] = []

        for ex in batch:
            out = self.run_example(ex, deterministic=False, return_transcript=True)
            transcript: DialogueTranscript = out["transcript"]
            ep_trans = self._collect_transitions(ex, transcript, out["correct"])
            for ag_idx, traj in ep_trans.items():
                all_transitions[ag_idx].extend(traj)
                ep_rewards.extend(tr.reward for tr in traj)

        total_losses: List[torch.Tensor] = []
        policy_losses: List[torch.Tensor] = []
        vf_losses: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        msg_val_losses: List[torch.Tensor] = []

        for ag_idx in range(self.cfg.n_agents):
            traj = all_transitions[ag_idx]
            if not traj:
                continue
            bd = self.mappo.compute_losses(
                actor=self.actors[ag_idx],
                critic=self.critics[ag_idx],
                msg_value_net=self.msg_value_nets[ag_idx],
                transitions=traj,
            )
            total_losses.append(bd.total_loss)
            policy_losses.append(bd.policy_loss.detach())
            vf_losses.append(bd.vf_loss.detach())
            entropies.append(bd.entropy_bonus.detach())
            msg_val_losses.append(bd.msg_value_loss.detach())

        if total_losses:
            loss = torch.stack(total_losses).mean()
        else:
            loss = (self.alpha * 0.0).sum()

        mean_reward = float(sum(ep_rewards) / len(ep_rewards)) if ep_rewards else 0.0
        self.log("train/reward", mean_reward, prog_bar=True, batch_size=len(batch))
        self.log("train/loss", loss, batch_size=len(batch))
        if policy_losses:
            self.log("train/policy_loss", torch.stack(policy_losses).mean(), batch_size=len(batch))
            self.log("train/vf_loss", torch.stack(vf_losses).mean(), batch_size=len(batch))
            self.log("train/entropy", torch.stack(entropies).mean(), batch_size=len(batch))
            self.log("train/msg_value_loss", torch.stack(msg_val_losses).mean(), batch_size=len(batch))
        return loss

    def validation_step(self, batch, batch_idx):
        for ex in batch:
            out = self.run_example(ex, deterministic=True)
            self.val_accuracy.update(ex.task, out["correct"])
            self.val_cost.update(out["tokens"])
            self.cost_efficiency.update(float(out["correct"]), out["tokens"])

    def on_validation_epoch_end(self) -> None:
        acc = self.val_accuracy.overall()
        self.log("val/accuracy", acc, prog_bar=True)
        self.log("val/mean_tokens", self.val_cost.mean(), prog_bar=True)
        self.log("val/cost_efficiency", self.cost_efficiency.compute())
        self.val_accuracy = TaskAccuracy()
        self.val_cost = TokenCost()
        self.cost_efficiency = CostEfficiency()

    def test_step(self, batch, batch_idx):
        for ex in batch:
            out = self.run_example(ex, deterministic=True)
            self.test_accuracy.update(ex.task, out["correct"])
            self.test_cost.update(out["tokens"])

    def on_test_epoch_end(self) -> None:
        self.log("test/accuracy", self.test_accuracy.overall())
        self.log("test/mean_tokens", self.test_cost.mean())

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.cfg.lr)
