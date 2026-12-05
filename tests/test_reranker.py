"""Tests for local FlashRank candidate ordering."""

from __future__ import annotations

import sys
from types import ModuleType

from app.vectorstore.chroma_store import SearchResult
from app.vectorstore.reranker import FlashRankReranker


def test_reranker_returns_cross_encoder_order(monkeypatch) -> None:
    class FakeRequest:
        def __init__(self, query, passages):
            self.query = query
            self.passages = passages

    flashrank = ModuleType("flashrank")
    flashrank.RerankRequest = FakeRequest
    monkeypatch.setitem(sys.modules, "flashrank", flashrank)

    class FakeRanker:
        def rerank(self, request):
            assert request.query == "question"
            assert request.passages[0]["text"] == "first"
            return [{"id": 1, "score": 0.92}, {"id": 0, "score": 0.13}]

    reranker = FlashRankReranker()
    reranker._ranker = FakeRanker()
    passages = [
        SearchResult("first", {"source": "first.pdf"}, 0.8),
        SearchResult("second", {"source": "second.pdf"}, 0.6),
    ]

    result = reranker.rerank("question", passages, top_k=1)

    assert len(result) == 1
    assert result[0].content == "second"
    assert result[0].source == "second.pdf"
    assert result[0].score == 0.92
