# DALA — Dynamic Auction-based Language Agent

> Reference implementation of **Cost-Effective Communication: An Auction-based
> Method for Language Agent Interaction** (Fan *et al.*, AAAI 2026, arXiv:2511.13193).

Multi-agent LLM systems tend to over-communicate: every agent talks every
round, every message costs tokens, and the bill grows super-linearly with
the number of agents. **DALA** reframes inter-agent communication as an
economic resource-allocation problem:

1. Each agent's **Token-Importance Actor** ($\pi_{\theta_i}$) annotates input
   tokens with continuous importance weights `[w]` before prompting its LLM to
   draft a candidate message $m_i^{(t)}$.
2. A **Message-Conditioned Value Network** ($V_{\theta_i}^V$) scores each
   candidate message given the observation, producing a normalized **value
   density** $\rho_i$, bid $b_i^{(t)} = \max(0, \rho_i)$, and a **tiered
   content format** (`Full` / `Summary` / `Keywords` / `Silence`).
3. A central **auctioneer** computes the hierarchical dynamic round budget
   $B_{\max}^{(t)} = \min(B_{\text{round}}^{(t)}, B_{\text{hard}})$ and runs a
   **Combinatorial VCG Auction** (0/1 Knapsack WDP via DP + exact VCG
   externality payments $p_j^{(t)}$). Legacy `first_price`, `second_price`,
   and `softmax` mechanisms remain available for ablations.
4. Agents are trained with **MAPPO** (clipped policy surrogate, clipped state
   critic loss, entropy bonus, and message value TD/MSE loss) using immediate
   rewards $r_i^{(t)} = \alpha \Delta_{\text{task}}^{(t)} - \beta p_i^{(t)} \mathbb{I}[a_i \in W_t]$.

---

## 📐 Repository layout

```
DALA/
├── src/dala/
│   ├── agents/        # bidder agent + auctioneer dialogue driver
│   │   ├── base.py
│   │   ├── bidder.py
│   │   └── auctioneer.py
│   ├── auction/       # mechanisms, hierarchical budget tracker, value/utility
│   │   ├── mechanism.py   # CombinatorialVCG / FirstPrice / SecondPrice / Softmax
│   │   ├── budget.py      # BudgetTracker (B_round, B_max) + BudgetExhausted
│   │   └── utility.py     # MessageValueNetwork, value density, TieredMessageFormatter,
│   │                      # Logprob / Entropy / Heuristic
│   ├── llm/           # pluggable backends
│   │   ├── base.py
│   │   ├── mock_backend.py        # deterministic, for CI / smoke runs
│   │   ├── openai_backend.py      # OpenAI chat-completions
│   │   ├── openrouter_backend.py  # OpenRouter (any upstream model)
│   │   ├── hf_backend.py          # transformers + apply_chat_template
│   │   └── registry.py
│   ├── data/          # Lightning DataModules for MMLU, GSM8K, HumanEval
│   ├── models/        # DALALightningModule + MAPPO (TokenImportanceActor, StateCritic, MAPPOTrainer)
│   ├── metrics/       # accuracy + token-cost + cost-efficiency
│   ├── utils/         # seeding, logging, answer parsing
│   └── config.py      # YAML → DataModule + LightningModule
├── configs/           # default.yaml, mmlu.yaml, gsm8k.yaml, humaneval.yaml,
│                      # budget_sweep.yaml, openrouter.yaml
├── scripts/           # train.py, eval.py, run_experiment.py, budget_sweep.py
├── tests/             # unit + MAPPO + end-to-end tests
└── experiments/       # smoke.sh
```
---

## 🚀 Quick start

```bash
pip install -e .[dev]
pytest -q                                                # 33 tests, all green
bash experiments/smoke.sh                                # 4-example smoke run
python scripts/run_experiment.py --config configs/default.yaml
```

Everything above runs **fully offline** on the built-in `MockBackend` — no
API keys required. That's what makes CI deterministic and lets you iterate
on the auction logic without spending a cent.

### Train the bidding policy

```bash
python scripts/train.py --config configs/mmlu.yaml
```

This fits the per-agent `α` coefficients on the training split and reports
`val/accuracy`, `val/mean_tokens`, and `val/cost_efficiency`.

### Budget-vs-accuracy sweep (Figure 3)

```bash
python scripts/budget_sweep.py --config configs/budget_sweep.yaml \
                               --output outputs/budget_sweep.json
```

Runs DALA at budgets `{256, 512, 1024, 1536, 2048}` tokens/example and dumps
the accuracy-cost curve to JSON.

---

## 🔌 LLM backends

| Backend      | YAML key       | Install                  | Auth                                   |
|--------------|----------------|--------------------------|----------------------------------------|
| Mock         | `mock`         | (built-in)               | —                                      |
| OpenAI       | `openai`       | `pip install dala[openai]` | `OPENAI_API_KEY`                     |
| **OpenRouter** | `openrouter` | `pip install dala[openai]` | `OPENROUTER_API_KEY`                 |
| HuggingFace  | `hf`           | `pip install dala[hf]`   | —                                      |

### OpenRouter

[OpenRouter](https://openrouter.ai) is a single OpenAI-compatible endpoint
that proxies dozens of upstream providers (Anthropic, OpenAI, Mistral,
Together, Groq, DeepSeek, …). One API key, one line of YAML, any model:

```yaml
model:
  backend: openrouter
  backend_kwargs:
    model: anthropic/claude-3.5-sonnet      # or openai/gpt-4o-mini, meta-llama/llama-3.1-70b-instruct, ...
    http_referer: https://github.com/waltstephen/Cost-Effective-Communication
    app_title: DALA
```

```bash
export OPENROUTER_API_KEY=sk-or-...
python scripts/run_experiment.py --config configs/openrouter.yaml
```

The backend gracefully falls back to a word-count token estimate when an
upstream provider doesn't return usage metadata, so budget accounting
stays honest.

### Switching backends from code

```python
from dala.llm import get_backend, list_backends

print(list_backends())            # ['hf', 'mock', 'openai', 'openrouter']
b = get_backend("openrouter", model="openai/gpt-4o-mini")
```

---

## 🧩 Configuration

Every experiment is a single YAML file composed of three sections:

```yaml
data:
  name: mmlu                       # mmlu | gsm8k | humaneval
  max_examples: 64
  factory:
    use_hf: true                   # flip to false for offline fallback

model:
  n_agents: 3
  mechanism: combinatorial_vcg     # combinatorial_vcg | first_price | second_price | softmax
  max_rounds: 4
  top_k: 1                         # speakers per round (for legacy mechanisms)
  budget: 2048                     # episode token budget B_episode
  b_hard: 512                      # instantaneous hard cap B_hard
  backend: mock                    # mock | openai | openrouter | hf
  specialties: [generalist, math, code]
  use_value_density: true
  use_tiered_formatting: true
  tau_full: 0.05
  tau_summary: 0.02
  tau_keywords: 0.005
  alpha_task: 1.0
  beta_cost: 0.1
  clip_eps: 0.2
  lr: 0.0003

trainer:                           # forwarded to pl.Trainer
  max_epochs: 3
  accelerator: cpu
```

---

## 📊 Metrics

DALA tracks three things per run:

- **Accuracy** — task-specific (MCQ letter match for MMLU, numeric match
  for GSM8K, `return`-presence heuristic for HumanEval smoke runs).
- **Token cost** — total prompt+completion tokens charged to the
  `BudgetTracker`, broken down per agent.
- **Cost efficiency** — the headline number: `accuracy / (mean_tokens / 1000)`.

---

## 🧪 Testing

```bash
pytest -q                          # 33 tests, ~1s on CPU
pytest --cov=dala --cov-report=term-missing
```

Tests cover the auction mechanisms (winner selection, clearing price,
reserve price, top-k, softmax determinism), the budget tracker (charging,
exhaustion, reset), utility estimators, the mock backend's determinism, the
answer parsers, each dataset's offline fallback, the backend registry, and
an end-to-end auctioneer → Lightning-module smoke path.

---

## 📄 Citation

```bibtex
@article{fan2025dala,
  title   = {Cost-Effective Communication: Auction-based Language Agent Interaction},
  author  = {Fan, Yijia and Zhang, Jusheng and Cai, Kaitong and Yang, Jing
             and Tang, Chengpei and Wang, Jian and Wang, Keze},
  journal = {arXiv preprint arXiv:2511.13193},
  year    = {2025}
}
```

## 📜 License

MIT — see [LICENSE](LICENSE).
