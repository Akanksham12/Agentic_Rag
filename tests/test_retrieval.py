"""Tests for retrieval and the agent control flow.

These use lightweight fakes for the LLM provider, embedder, and vector store so
the graph's *decision logic* (routing, the bounded reformulation loop, the
grounding gate, abstention, refusal) is verified deterministically and fast,
without a live model or network.
"""

from __future__ import annotations

import app.agent.graph as graph_module
from app.agent.graph import RagAgent, build_graph
from app.agent.nodes import AgentNodes
from app.agent.prompts import IDK_MESSAGE, REFUSE_MESSAGE
from app.config import Settings
from app.llm.base import LLMProvider, Message
from app.vectorstore.chroma_store import SearchResult


class FakeReranker:
    def __init__(self) -> None:
        self.call = None

    def rerank(self, query, results, top_k):
        self.call = {"query": query, "candidate_count": len(results), "top_k": top_k}
        return results[:top_k]


class FakeProvider(LLMProvider):
    """Provider whose structured verdicts are fixed per construction.

    ``generate_json`` inspects which node's system prompt it received (via a
    distinctive keyword) and returns the configured verdict.
    """

    name = "fake"

    def __init__(
        self,
        route: str = "retrieve",
        relevant: bool = True,
        grounded: bool = True,
        answer: str = "FAKE ANSWER [1]",
    ) -> None:
        self.route = route
        self.relevant = relevant
        self.grounded = grounded
        self.answer = answer

    def generate(self, messages: list[Message], temperature: float = 0.0, max_tokens=None) -> str:
        return self.answer

    def generate_json(self, messages: list[Message], temperature: float = 0.0) -> dict:
        text = " ".join(m["content"] for m in messages).lower()
        if "classify" in text:
            return {"route": self.route}
        if "relevance grader" in text:
            return {"relevant": self.relevant}
        if "rewrite" in text:
            return {"query": "rewritten query"}
        if "supported" in text:
            return {"grounded": self.grounded}
        return {}


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


class FakeStore:
    def __init__(
        self, results: list[SearchResult], fallback: list[SearchResult] | None = None
    ) -> None:
        self._results = results
        self._fallback = fallback or []

    def similarity_search(self, embedding, top_k=None) -> list[SearchResult]:
        return self._results

    def keyword_search(self, query: str, top_k=None) -> list[SearchResult]:
        return self._fallback

    def count(self) -> int:
        return len(self._results)


def make_agent(
    route: str = "retrieve",
    relevant: bool = True,
    grounded: bool = True,
    results: list[SearchResult] | None = None,
    settings: Settings | None = None,
):
    if results is None:
        results = [SearchResult("context about transformers", {"source": "a.pdf"}, 0.9)]
    settings = settings or Settings(max_attempts=2)
    nodes = AgentNodes(
        provider=FakeProvider(route=route, relevant=relevant, grounded=grounded),
        embedder=FakeEmbedder(),
        store=FakeStore(results),
        reranker=FakeReranker(),
        settings=settings,
    )
    return build_graph(nodes, settings)


# -- retrieve node -----------------------------------------------------------


def test_retrieve_increments_attempts_and_returns_hits() -> None:
    reranker = FakeReranker()
    nodes = AgentNodes(
        provider=FakeProvider(),
        embedder=FakeEmbedder(),
        store=FakeStore([SearchResult("x", {"source": "a"}, 0.5)]),
        reranker=reranker,
        settings=Settings(top_k=8),
    )
    out = nodes.retrieve({"question": "q", "attempts": 0})
    assert out["attempts"] == 1
    assert len(out["retrieved"]) == 1
    assert reranker.call == {"query": "q", "candidate_count": 1, "top_k": 8}


def test_retrieve_uses_keyword_fallback_for_weak_semantic_results() -> None:
    weak = [SearchResult("random chunk", {"source": "chain.pdf"}, 0.01)]
    strong = [
        SearchResult(
            "BERT stands for Bidirectional Encoder Representations from Transformers.",
            {"source": "bert.pdf"},
            0.9,
        )
    ]
    nodes = AgentNodes(
        provider=FakeProvider(),
        embedder=FakeEmbedder(),
        store=FakeStore(weak, strong),
        reranker=FakeReranker(),
        settings=Settings(),
    )
    out = nodes.retrieve({"question": "what does BERT stand for?", "attempts": 0})
    assert out["attempts"] == 1
    assert out["retrieved"][0].source == "bert.pdf"


# -- routing -----------------------------------------------------------------


def test_out_of_scope_query_is_refused() -> None:
    agent = make_agent(route="refuse")
    final = agent.invoke({"question": "what's the weather?", "attempts": 0})
    assert final.get("refused") is True
    assert final["abstained"] is True
    assert final["answer"] == REFUSE_MESSAGE


def test_direct_route_answers_without_retrieval() -> None:
    agent = make_agent(route="direct")
    final = agent.invoke({"question": "hi", "attempts": 0})
    assert final["route"] == "direct"
    assert "FAKE ANSWER" in final["answer"]
    assert final["sources"] == []


# -- corrective loop + grounding --------------------------------------------


def test_relevant_docs_produce_grounded_cited_answer() -> None:
    agent = make_agent(route="retrieve", relevant=True, grounded=True)
    final = agent.invoke({"question": "what is a transformer?", "attempts": 0})
    assert "FAKE ANSWER" in final["answer"]
    assert final["grounded"] is True
    assert final["abstained"] is False
    assert final["sources"]


def test_model_idk_answer_is_marked_abstained() -> None:
    nodes = AgentNodes(
        provider=FakeProvider(answer=IDK_MESSAGE),
        embedder=FakeEmbedder(),
        store=FakeStore([SearchResult("context", {"source": "lora.pdf"}, 0.9)]),
        reranker=FakeReranker(),
        settings=Settings(enable_grounding_check=False),
    )
    result = nodes.generate(
        {"question": "What problem does LoRA address?", "retrieved": nodes.store._results}
    )
    assert result["abstained"] is True


def test_persistently_weak_retrieval_exhausts_retries_then_abstains() -> None:
    agent = make_agent(route="retrieve", relevant=False, settings=Settings(max_attempts=2))
    final = agent.invoke({"question": "q", "attempts": 0})
    assert final["abstained"] is True
    assert final["answer"] == IDK_MESSAGE
    assert final["attempts"] == 2  # looped exactly up to the bound


def test_ungrounded_answer_is_replaced_by_abstention() -> None:
    agent = make_agent(route="retrieve", relevant=True, grounded=False)
    final = agent.invoke({"question": "q", "attempts": 0})
    assert final["abstained"] is True
    assert final["answer"] == IDK_MESSAGE


def test_grounding_gate_can_be_disabled() -> None:
    settings = Settings(max_attempts=2, enable_grounding_check=False)
    agent = make_agent(route="retrieve", relevant=True, grounded=False, settings=settings)
    final = agent.invoke({"question": "q", "attempts": 0})
    # With the gate off, the answer stands even though grounded would be False.
    assert "FAKE ANSWER" in final["answer"]
    assert final["abstained"] is False


def test_transform_query_keeps_query_generic() -> None:
    class GenericProvider(FakeProvider):
        def generate_json(self, messages, temperature=0.0):
            return {"query": "What is LoRa?"}

    nodes = AgentNodes(
        provider=GenericProvider(),
        embedder=FakeEmbedder(),
        store=FakeStore([]),
        reranker=FakeReranker(),
        settings=Settings(),
    )
    out = nodes.transform_query({"question": "What is LoRa?"})
    assert "Low-Rank Adaptation" not in out["rewritten_question"]
    assert "LoRa" in out["rewritten_question"]


def test_agent_uses_request_key_without_mutating_shared_provider(monkeypatch) -> None:
    settings = Settings(enable_grounding_check=False)
    shared_provider = FakeProvider()
    request_provider = FakeProvider()
    nodes = AgentNodes(
        provider=shared_provider,
        embedder=FakeEmbedder(),
        store=FakeStore([SearchResult("context", {"source": "paper.pdf"}, 0.9)]),
        reranker=FakeReranker(),
        settings=settings,
    )
    captured = {}

    def make_request_provider(name, api_key):
        captured.update(name=name, api_key=api_key)
        return request_provider

    monkeypatch.setattr(graph_module, "get_provider", make_request_provider)
    agent = RagAgent(nodes=nodes, settings=settings)

    agent.run("question", api_key="visitor-key")

    assert captured == {"name": "groq", "api_key": "visitor-key"}
    assert agent.nodes.provider is shared_provider
