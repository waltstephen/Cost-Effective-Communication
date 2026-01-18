"""MAPPO actor, state critic, and loss functions for DALA (AAAI 2026, Eq. 7-12).

Components:
* :class:`TokenImportanceActor` — diagonal Gaussian policy
  ``pi_{theta_i}(a_i^(t) | o_i^(t))`` producing a continuous importance weight
  per input token, exact log-probabilities & entropy ``S[pi_{theta_i}]``, and
  prompt annotation interleaving words with ``[w]`` weights + meta-instruction.
* :class:`StateCritic` — state value network ``V_{theta_i}(o_i^(t))`` for GAE
  and clipped value loss (Eq. 9).
* :func:`compute_immediate_reward` (Eq. 11), :func:`compute_gae` (discounted
  returns ``R_i^(t)`` & GAE advantages ``A_i^(t)``), and
  :class:`MAPPOTrainer` implementing Eq. 7-12.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from dala.auction.utility import MessageValueNetwork, _TextEncoder, hash_tokenize


IMPORTANCE_META_INSTRUCTION = (
    "Note: Numeric values in brackets [w] following each token indicate its "
    "estimated importance weight (higher means more critical to focus on)."
)


@dataclass
class ActorSample:
    """Output of :meth:`TokenImportanceActor.sample`."""

    tokens: List[str]
    action: torch.Tensor        # raw Gaussian action vector (seq_len,)
    weights: torch.Tensor       # sigmoid-mapped importance weights in (0, 1)
    log_prob: torch.Tensor      # scalar sum/mean log pi(a | o)
    entropy: torch.Tensor       # scalar entropy S[pi](o)
    annotated_prompt: str


class TokenImportanceActor(nn.Module):
    """Continuous-action token-importance policy ``pi_theta(a | o)``.

    Given an observation/prompt string, encodes each whitespace token with a
    lightweight hash embedding + contextual residual MLP, and outputs diagonal
    Gaussian parameters ``(mean, log_std)`` per token. Raw actions ``a`` are
    sampled from ``Normal(mean, exp(log_std))`` (giving exact log-probs and
    entropy) and mapped via ``sigmoid(a)`` to ``(0, 1)`` importance weights
    formatted as ``word [0.85] ...``.
    """

    def __init__(
        self,
        vocab_size: int = 4096,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        max_len: int = 128,
        log_std_min: float = -4.0,
        log_std_max: float = 1.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.context_proj = nn.Linear(embed_dim, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.log_std_head = nn.Linear(hidden_dim, 1)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, observation: str) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """Return ``(tokens, mean, std)`` for each token in ``observation``."""
        words = observation.split()[: self.max_len]
        if not words:
            words = [""]
        ids = hash_tokenize(" ".join(words), vocab_size=self.vocab_size, max_len=self.max_len)
        t = torch.tensor(ids, dtype=torch.long, device=self.device)
        tok_emb = self.embedding(t)  # (L, D)
        ctx = torch.tanh(self.context_proj(tok_emb.mean(dim=0, keepdim=True))).expand_as(tok_emb)
        h = self.mlp(torch.cat([tok_emb, ctx], dim=-1))  # (L, H)
        mean = self.mean_head(h).squeeze(-1)  # (L,)
        log_std = torch.clamp(self.log_std_head(h).squeeze(-1), self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        return words, mean, std

    def format_annotated_prompt(
        self,
        tokens: Sequence[str],
        weights: Sequence[float],
        *,
        include_meta_instruction: bool = True,
    ) -> str:
        """Interleave tokens with ``[w]`` importance weights and meta-instruction."""
        parts = [f"{tok} [{w:.2f}]" for tok, w in zip(tokens, weights) if tok]
        body = " ".join(parts)
        if include_meta_instruction:
            return f"{IMPORTANCE_META_INSTRUCTION}\n{body}" if body else IMPORTANCE_META_INSTRUCTION
        return body

    def sample(
        self,
        observation: str,
        *,
        deterministic: bool = False,
        include_meta_instruction: bool = True,
    ) -> ActorSample:
        """Sample token importance weights and build the annotated prompt."""
        tokens, mean, std = self.forward(observation)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.rsample()
        # Mean over token positions keeps log-prob scale invariant to prompt length.
        log_prob = dist.log_prob(action).mean()
        entropy = dist.entropy().mean()
        weights = torch.sigmoid(action)
        annotated = self.format_annotated_prompt(
            tokens,
            [float(w) for w in weights.detach().cpu().tolist()],
            include_meta_instruction=include_meta_instruction,
        )
        return ActorSample(
            tokens=tokens,
            action=action,
            weights=weights,
            log_prob=log_prob,
            entropy=entropy,
            annotated_prompt=annotated,
        )

    def evaluate_actions(
        self,
        observation: str,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Re-evaluate ``(log_prob, entropy)`` for a previously sampled action."""
        _, mean, std = self.forward(observation)
        dist = Normal(mean, std)
        act = action.to(mean.device)
        if act.shape != mean.shape:
            # Guard against rare length mismatch.
            n = min(act.numel(), mean.numel())
            dist = Normal(mean[:n], std[:n])
            act = act[:n]
        log_prob = dist.log_prob(act).mean()
        entropy = dist.entropy().mean()
        return log_prob, entropy


class StateCritic(nn.Module):
    """State value network ``V_{theta_i}(o_i^(t))`` for MAPPO GAE & clipped VF loss."""

    def __init__(
        self,
        vocab_size: int = 4096,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        max_len: int = 128,
    ):
        super().__init__()
        self.encoder = _TextEncoder(vocab_size=vocab_size, embed_dim=embed_dim, max_len=max_len)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, observation: str) -> torch.Tensor:
        h = self.encoder(observation, self.device)
        return self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# Reward (Eq. 11), GAE Returns/Advantages, and MAPPO Losses (Eq. 7-12)
# ---------------------------------------------------------------------------

def compute_immediate_reward(
    delta_task: float,
    vcg_payment: float,
    is_winner: bool,
    *,
    alpha_task: float = 1.0,
    beta_cost: float = 0.1,
) -> float:
    """Immediate reward (Eq. 11):

    ``r_i^(t) = alpha * Delta_task^(t) - beta * p_i^(t) * I[a_i in W_t]``
    """
    cost_term = float(vcg_payment) if is_winner else 0.0
    return float(alpha_task) * float(delta_task) - float(beta_cost) * cost_term


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    next_value: float = 0.0,
) -> Tuple[List[float], List[float]]:
    """Compute discounted returns ``R^(t)`` and GAE advantages ``A^(t)``."""
    T = len(rewards)
    if T != len(values):
        raise ValueError("rewards and values must have the same length")
    if T == 0:
        return [], []

    advantages = [0.0] * T
    returns = [0.0] * T
    gae = 0.0
    v_next = float(next_value)
    for t in range(T - 1, -1, -1):
        delta = float(rewards[t]) + gamma * v_next - float(values[t])
        gae = delta + gamma * gae_lambda * gae
        advantages[t] = gae
        returns[t] = gae + float(values[t])
        v_next = float(values[t])
    return returns, advantages


@dataclass
class Transition:
    """Single-step rollout record for one agent in one auction round."""

    agent_id: str
    observation: str
    action: torch.Tensor
    old_log_prob: float
    old_value: float
    message: str
    is_winner: bool
    vcg_payment: float
    reward: float = 0.0
    ret: float = 0.0
    advantage: float = 0.0


@dataclass
class MAPPOLossBreakdown:
    total_loss: torch.Tensor
    policy_loss: torch.Tensor
    vf_loss: torch.Tensor
    entropy_bonus: torch.Tensor
    msg_value_loss: torch.Tensor


@dataclass
class MAPPOConfig:
    clip_eps: float = 0.2
    vf_coef: float = 0.5         # c_1 in Eq. 10
    ent_coef: float = 0.01       # c_2 in Eq. 10
    msg_val_coef: float = 0.5    # weight on L_value (Eq. 12)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    alpha_task: float = 1.0
    beta_cost: float = 0.1
    normalize_advantages: bool = True


class MAPPOTrainer:
    """Computes MAPPO losses (Eq. 7-12) for DALA agents."""

    def __init__(self, cfg: Optional[MAPPOConfig] = None):
        self.cfg = cfg or MAPPOConfig()

    def compute_losses(
        self,
        actor: TokenImportanceActor,
        critic: StateCritic,
        msg_value_net: MessageValueNetwork,
        transitions: Sequence[Transition],
    ) -> MAPPOLossBreakdown:
        """Compute Eq. 7-12 losses over a batch of transitions for an agent."""
        device = actor.device
        if not transitions:
            zero = torch.zeros((), device=device, requires_grad=True)
            return MAPPOLossBreakdown(zero, zero, zero, zero, zero)

        advs = torch.tensor([tr.advantage for tr in transitions], dtype=torch.float32, device=device)
        if self.cfg.normalize_advantages and advs.numel() > 1:
            advs = (advs - advs.mean()) / (advs.std(unbiased=False) + 1e-8)

        rets = torch.tensor([tr.ret for tr in transitions], dtype=torch.float32, device=device)
        old_lps = torch.tensor([tr.old_log_prob for tr in transitions], dtype=torch.float32, device=device)
        old_vals = torch.tensor([tr.old_value for tr in transitions], dtype=torch.float32, device=device)

        new_lps: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        new_vals: List[torch.Tensor] = []
        winner_msg_preds: List[torch.Tensor] = []
        winner_msg_targets: List[torch.Tensor] = []

        for idx, tr in enumerate(transitions):
            lp, ent = actor.evaluate_actions(tr.observation, tr.action)
            new_lps.append(lp)
            entropies.append(ent)
            new_vals.append(critic(tr.observation))
            if tr.is_winner and tr.message:
                winner_msg_preds.append(msg_value_net(tr.message, tr.observation))
                winner_msg_targets.append(rets[idx])

        new_lp_t = torch.stack(new_lps)
        ent_t = torch.stack(entropies)
        new_val_t = torch.stack(new_vals)

        # Eq. 7-8: Policy ratio & Clipped Surrogate Objective L^CLIP (negated for minimization).
        eps = self.cfg.clip_eps
        ratios = torch.exp(torch.clamp(new_lp_t - old_lps, min=-20.0, max=20.0))
        surr1 = ratios * advs
        surr2 = torch.clamp(ratios, 1.0 - eps, 1.0 + eps) * advs
        policy_loss = -torch.min(surr1, surr2).mean()

        # Eq. 9: Clipped Value Function Loss L^VF.
        v_clipped = old_vals + torch.clamp(new_val_t - old_vals, -eps, eps)
        vf_unclipped = (new_val_t - rets) ** 2
        vf_clipped = (v_clipped - rets) ** 2
        vf_loss = 0.5 * torch.max(vf_unclipped, vf_clipped).mean()

        # Eq. 10: Entropy bonus S[pi](o).
        entropy_bonus = ent_t.mean()

        # Eq. 12: Message-Conditioned Value Network TD/MSE loss on broadcast messages.
        if winner_msg_preds:
            msg_pred_t = torch.stack(winner_msg_preds)
            msg_tgt_t = torch.stack(winner_msg_targets)
            msg_value_loss = F.mse_loss(msg_pred_t, msg_tgt_t)
        else:
            # Keep graph connected cleanly with zero contribution when agent didn't win.
            msg_value_loss = torch.zeros((), device=device)

        total_loss = (
            policy_loss
            + self.cfg.vf_coef * vf_loss
            - self.cfg.ent_coef * entropy_bonus
            + self.cfg.msg_val_coef * msg_value_loss
        )
        return MAPPOLossBreakdown(
            total_loss=total_loss,
            policy_loss=policy_loss,
            vf_loss=vf_loss,
            entropy_bonus=entropy_bonus,
            msg_value_loss=msg_value_loss,
        )
