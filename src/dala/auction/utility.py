"""Utility estimators, Message-Conditioned Value Network (Eq. 2), Normalized
Value Density (Eq. 3-4), and Tiered Content Strategy (DALA §3.2).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Tuple

import torch
import torch.nn as nn

from dala.llm.base import LLMBackend, LLMResponse, Message
class UtilityEstimator(Protocol):
    name: str

    def estimate(
        self,
        response: LLMResponse,
        *,
        history: Sequence[Message] = (),
        agent_id: Optional[str] = None,
    ) -> float:
        ...


@dataclass
class LogprobUtility:
    """Higher confidence = higher utility (uses response logprob)."""

    name: str = "logprob"
    default: float = 0.0

    def estimate(self, response, *, history=(), agent_id=None) -> float:
        lp = response.logprob if response.logprob is not None else self.default
        # Map logprob into ~[0, 1] with a soft sigmoid.
        return 1.0 / (1.0 + math.exp(-lp))


@dataclass
class EntropyUtility:
    """Lower entropy = higher utility, approximated from logprob magnitude."""

    name: str = "entropy"

    def estimate(self, response, *, history=(), agent_id=None) -> float:
        lp = response.logprob if response.logprob is not None else 0.0
        h = max(0.0, -lp)
        return math.exp(-h)


@dataclass
class HeuristicUtility:
    """Length + novelty heuristic used as the default in the paper's ablation.

    We reward messages that are long enough to be informative but not so long
    that they blow the budget, and that introduce tokens not already seen in
    the conversation history.
    """

    name: str = "heuristic"
    length_sweet_spot: int = 60
    novelty_weight: float = 0.5

    def estimate(self, response, *, history=(), agent_id=None) -> float:
        toks = response.text.split()
        if not toks:
            return 0.0
        # Length term: 1.0 at sweet spot, falls off quadratically.
        length_score = math.exp(-((len(toks) - self.length_sweet_spot) ** 2) / (2 * self.length_sweet_spot ** 2))

        seen = set()
        for m in history:
            seen.update(m.content.lower().split())
        novel = sum(1 for t in toks if t.lower() not in seen)
        novelty_score = novel / len(toks)

        return float((1 - self.novelty_weight) * length_score + self.novelty_weight * novelty_score)


# ---------------------------------------------------------------------------
# Lightweight deterministic text tokenization & embedding (no external downloads)
# ---------------------------------------------------------------------------

def hash_tokenize(text: str, vocab_size: int = 4096, max_len: int = 128) -> List[int]:
    """Deterministic whitespace hash tokenizer mapping words into [1, vocab_size-1]."""
    words = text.split()[:max_len]
    if not words:
        return [0]
    ids: List[int] = []
    for w in words:
        h = hashlib.blake2b(w.lower().encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(h, "little") % (vocab_size - 1) + 1
        ids.append(idx)
    return ids


class _TextEncoder(nn.Module):
    """Lightweight embedding + self-attention pooling encoder for messages/observations."""

    def __init__(self, vocab_size: int = 4096, embed_dim: int = 64, max_len: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.pool_query = nn.Linear(embed_dim, 1)

    def encode_tokens(self, text: str, device: torch.device) -> torch.Tensor:
        """Return token representations of shape ``(seq_len, embed_dim)``."""
        ids = hash_tokenize(text, vocab_size=self.vocab_size, max_len=self.max_len)
        t = torch.tensor(ids, dtype=torch.long, device=device)
        emb = torch.tanh(self.proj(self.embedding(t)))
        return emb

    def forward(self, text: str, device: torch.device) -> torch.Tensor:
        """Return pooled vector representation of shape ``(embed_dim,)``."""
        toks = self.encode_tokens(text, device)
        attn = torch.softmax(self.pool_query(toks).squeeze(-1), dim=0)
        return (toks * attn.unsqueeze(-1)).sum(dim=0)


class MessageValueNetwork(nn.Module):
    """Message-Conditioned Value Network V_theta^V (Eq. 2):

    ``v_i(m, o_i^(t)) = g_V(phi_M(m) (+) phi_O(o_i^(t)); theta_i^V)``

    Uses a message encoder ``phi_M``, an observation encoder ``phi_O``, a gated
    cross-fusion operator ``(+)``, and an MLP head ``g_V``.
    Also implements the :class:`UtilityEstimator` interface via ``estimate()``.
    """

    name: str = "message_value_network"

    def __init__(
        self,
        vocab_size: int = 4096,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        max_len: int = 128,
    ):
        super().__init__()
        self.phi_m = _TextEncoder(vocab_size=vocab_size, embed_dim=embed_dim, max_len=max_len)
        self.phi_o = _TextEncoder(vocab_size=vocab_size, embed_dim=embed_dim, max_len=max_len)
        # Gated fusion: gate = sigmoid(W_g [h_m; h_o]), fused = gate * h_m + (1 - gate) * h_o
        # concatenated with elementwise interaction h_m * h_o.
        self.gate = nn.Linear(embed_dim * 2, embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, message: str, observation: str) -> torch.Tensor:
        """Compute scalar value tensor ``v_i(m, o_i^(t))`` with gradient."""
        dev = self.device
        h_m = self.phi_m(message, dev)
        h_o = self.phi_o(observation, dev)
        g = torch.sigmoid(self.gate(torch.cat([h_m, h_o], dim=-1)))
        fused = g * h_m + (1.0 - g) * h_o
        interaction = h_m * h_o
        val = self.head(torch.cat([fused, interaction], dim=-1)).squeeze(-1)
        return val

    def forward_batch(self, messages: Sequence[str], observations: Sequence[str]) -> torch.Tensor:
        """Compute values for a batch of (message, observation) pairs."""
        if len(messages) != len(observations):
            raise ValueError("messages and observations must have the same length")
        if not messages:
            return torch.empty(0, device=self.device)
        return torch.stack([self.forward(m, o) for m, o in zip(messages, observations)])

    def estimate(
        self,
        response: LLMResponse,
        *,
        history: Sequence[Message] = (),
        agent_id: Optional[str] = None,
    ) -> float:
        obs = "\n".join(m.content for m in history)
        with torch.no_grad():
            return float(self.forward(response.text, obs).item())


# ---------------------------------------------------------------------------
# Normalized Value Density & Bidding Function (Eq. 3-4)
# ---------------------------------------------------------------------------

def compute_value_density(
    values: Sequence[float],
    lengths: Sequence[int],
    *,
    eps: float = 1e-6,
) -> Tuple[List[float], List[float]]:
    """Compute normalized value densities ``rho_i`` (Eq. 3) and bids ``b_i`` (Eq. 4).

    ``rho_i = ((v_i - v_bar) / (sigma_v + eps)) * (1 / L(m_i))``
    ``b_i   = max(0, rho_i)``

    When only one value is provided (or variance is zero), ``sigma_v = 0``.
    Returns ``(densities, bids)``.
    """
    if len(values) != len(lengths):
        raise ValueError("values and lengths must have the same length")
    n = len(values)
    if n == 0:
        return [], []
    mean_v = sum(values) / n
    var_v = sum((v - mean_v) ** 2 for v in values) / n
    std_v = math.sqrt(var_v)

    densities: List[float] = []
    bids: List[float] = []
    for v, length in zip(values, lengths):
        L = max(1, int(length))
        if std_v < 1e-12 and n == 1:
            # Single agent: fall back to raw positive value / length so a lone agent can bid.
            rho = float(v) / L
        else:
            rho = ((float(v) - mean_v) / (std_v + eps)) / L
        densities.append(rho)
        bids.append(max(0.0, rho))
    return densities, bids


# ---------------------------------------------------------------------------
# Tiered Content Strategy (DALA §3.2)
# ---------------------------------------------------------------------------

TIER_FULL = "full"
TIER_SUMMARY = "summary"
TIER_KEYWORDS = "keywords"
TIER_SILENCE = "silence"


@dataclass
class TieredMessageFormatter:
    """Format candidate messages into Full / Summary / Keywords / Silence tiers
    according to normalized value density ``rho_i`` and thresholds
    ``tau_full > tau_summary > tau_keywords > 0``.
    """

    tau_full: float = 0.05
    tau_summary: float = 0.02
    tau_keywords: float = 0.005
    summary_max_words: int = 24
    keywords_max_words: int = 8

    def __post_init__(self) -> None:
        if not (self.tau_full > self.tau_summary > self.tau_keywords > 0.0):
            raise ValueError(
                "Thresholds must satisfy tau_full > tau_summary > tau_keywords > 0; "
                f"got ({self.tau_full}, {self.tau_summary}, {self.tau_keywords})"
            )

    def select_tier(self, rho: float) -> str:
        if rho >= self.tau_full:
            return TIER_FULL
        if rho >= self.tau_summary:
            return TIER_SUMMARY
        if rho >= self.tau_keywords:
            return TIER_KEYWORDS
        return TIER_SILENCE

    def format_message(
        self,
        message: str,
        rho: float,
        *,
        backend: Optional[LLMBackend] = None,
        use_secondary_prompt: bool = False,
    ) -> Tuple[str, str]:
        """Return ``(formatted_message, tier)``.

        For ``Summary`` and ``Keywords``, optionally invokes ``backend`` with a
        secondary compression prompt when ``use_secondary_prompt=True``; otherwise
        applies a fast deterministic extractive compression so offline/mock runs
        stay cheap and deterministic.
        """
        tier = self.select_tier(rho)
        if tier == TIER_SILENCE or not message.strip():
            return "", TIER_SILENCE
        if tier == TIER_FULL:
            return message, TIER_FULL
        if tier == TIER_SUMMARY:
            if use_secondary_prompt and backend is not None:
                prompt = Message(
                    role="user",
                    content=(
                        "Summarize the following message concisely while preserving "
                        f"any final answer or conclusion:\n{message}"
                    ),
                )
                resp = backend.generate([prompt], max_tokens=self.summary_max_words, temperature=0.0)
                if resp.text.strip():
                    return resp.text.strip(), TIER_SUMMARY
            words = message.split()
            if len(words) <= self.summary_max_words:
                return message, TIER_SUMMARY
            return " ".join(words[: self.summary_max_words]), TIER_SUMMARY
        # TIER_KEYWORDS
        if use_secondary_prompt and backend is not None:
            prompt = Message(
                role="user",
                content=(
                    "Extract only the key terms and final answer from the following "
                    f"message as a short keyword list:\n{message}"
                ),
            )
            resp = backend.generate([prompt], max_tokens=self.keywords_max_words, temperature=0.0)
            if resp.text.strip():
                return resp.text.strip(), TIER_KEYWORDS
        seen = set()
        kws: List[str] = []
        for w in message.split():
            lw = w.lower().strip(".,;:!?()[]{}")
            if lw and lw not in seen:
                seen.add(lw)
                kws.append(w)
            if len(kws) >= self.keywords_max_words:
                break
        return " ".join(kws), TIER_KEYWORDS
