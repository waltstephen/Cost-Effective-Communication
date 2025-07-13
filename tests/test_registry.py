from dala.llm import list_backends
from dala.llm.registry import _REGISTRY


def test_mock_is_registrable():
    from dala.llm import get_backend

    b = get_backend("mock", seed=0)
    assert b.name == "mock"


def test_list_backends_includes_openrouter():
    names = list_backends()
    assert {"mock", "openai", "openrouter", "hf"}.issubset(set(names))


def test_openrouter_requires_api_key(monkeypatch):
    # Clear whatever may be set in CI.
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from dala.llm.openrouter_backend import OpenRouterBackend

    try:
        OpenRouterBackend(model="openai/gpt-4o-mini")
    except ValueError as e:
        assert "OPENROUTER_API_KEY" in str(e)
    except ImportError:
        # openai SDK not installed in this env — treat as skipped.
        return
    else:
        raise AssertionError("expected ValueError when no key is set")
