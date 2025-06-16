# Contributing to DALA

Thanks for your interest! DALA is a research codebase — the goal is to stay
small, readable, and faithful to the paper.

## Development setup

```bash
git clone https://github.com/waltstephen/Cost-Effective-Communication.git
cd Cost-Effective-Communication
pip install -e .[dev]
pytest -q
```

All tests must pass on Python 3.9, 3.10, and 3.11. CI checks the same.

## Before you open a PR

- `pytest -q` is green locally.
- New public functions have at least one test.
- New files include a one-line module docstring explaining *why* they exist.
- If you touch the auction mechanism or the budget tracker, please also run
  `bash experiments/smoke.sh` and paste the summary line in the PR body.
- Keep comments minimal; prefer a clear name over a comment.

## Design principles

1. **The mock backend must always work offline.** CI must never need an API
   key. If you add a feature that requires a real LLM, gate it behind a
   `pytest.mark.skipif` that checks for the env var.
2. **Budget accounting is load-bearing.** Every token spent in a round has
   to flow through `BudgetTracker.charge`; never increment `spent` by hand.
3. **The Lightning module should stay non-gradient-heavy.** DALA's only
   learnable parameter is the per-agent `α` vector; do not smuggle in
   backbone fine-tuning without discussion.

## Style

- Black / ruff, line length 100.
- Type hints on all public functions.
- Dataclasses over ad-hoc dicts where the shape is stable.

## Reporting bugs

Please include: a minimal config, the full error, your Python version, and
whether it reproduces with `backend: mock`. The mock backend is
deterministic, so bugs that only appear there are usually the easiest to
triage.
