import pytest
from agents.content_agents import get_llm, run_content_crew


def test_missing_openai_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_llm()


def test_short_topic_raises(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key")
    with pytest.raises(ValueError, match="3 characters"):
        run_content_crew("AI")