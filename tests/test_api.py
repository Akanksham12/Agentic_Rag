"""API tests for per-request Groq credentials."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.models import QueryRequest
from app.api.routes import query
from app.config import Settings


class FakeAgent:
    def __init__(self) -> None:
        self.kwargs = None

    def run(self, question: str, top_k: int | None = None, api_key: str | None = None) -> dict:
        self.kwargs = {"question": question, "top_k": top_k, "api_key": api_key}
        return {
            "answer": "Answer",
            "sources": [],
            "route_taken": "direct",
            "attempts": 0,
            "grounded": None,
            "abstained": False,
        }


def make_request(provider: str = "groq") -> tuple[SimpleNamespace, FakeAgent]:
    agent = FakeAgent()
    state = SimpleNamespace(settings=Settings(llm_provider=provider), agent=agent)
    return SimpleNamespace(app=SimpleNamespace(state=state)), agent


def test_groq_query_requires_request_key() -> None:
    request, agent = make_request()

    with pytest.raises(HTTPException) as exc_info:
        query(request, QueryRequest(question="What is RAG?"))

    assert exc_info.value.status_code == 422
    assert agent.kwargs is None


def test_groq_query_forwards_request_key() -> None:
    request, agent = make_request()

    query(request, QueryRequest(question="What is RAG?"), groq_api_key=" visitor-key ")

    assert agent.kwargs == {
        "question": "What is RAG?",
        "top_k": None,
        "api_key": "visitor-key",
    }


def test_ollama_query_does_not_require_groq_key() -> None:
    request, agent = make_request(provider="ollama")

    query(request, QueryRequest(question="What is RAG?"))

    assert agent.kwargs["api_key"] is None
