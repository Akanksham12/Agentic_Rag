"""Local FlashRank cross-encoder for reordering dense retrieval candidates."""

from __future__ import annotations

from typing import Any

from app.vectorstore.chroma_store import SearchResult


class FlashRankReranker:
    """Rerank retrieved passages by scoring each against the original query.

    FlashRank and its small ONNX model are loaded only when a query reaches
    retrieval, so local/direct/refused queries do not pay the initialization cost.
    """

    def __init__(self) -> None:
        self._ranker: Any | None = None

    def _get_ranker(self) -> Any:
        if self._ranker is None:
            from flashrank import Ranker

            self._ranker = Ranker()
        return self._ranker

    def rerank(
        self, query: str, results: list[SearchResult], top_k: int
    ) -> list[SearchResult]:
        """Return the most query-relevant candidates in cross-encoder order."""
        if not results:
            return []

        from flashrank import RerankRequest

        request = RerankRequest(
            query=query,
            passages=[
                {"id": index, "text": result.content}
                for index, result in enumerate(results)
            ],
        )
        ranked = self._get_ranker().rerank(request)
        return [
            SearchResult(
                content=results[item["id"]].content,
                metadata=results[item["id"]].metadata,
                score=float(item["score"]),
            )
            for item in ranked[:top_k]
        ]
