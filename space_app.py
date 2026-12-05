"""Gradio entry point for the Hugging Face Space."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import spaces

from app.agent.graph import RagAgent
from app.config import get_settings
from app.ingestion.pipeline import IngestionPipeline
from app.logging import configure_logging, get_logger
from scripts.ingest_corpus import download_corpus

logger = get_logger("gradio_app")


def build_agent() -> RagAgent:
    """Create the agent and ensure the demo corpus is indexed."""
    configure_logging()
    settings = get_settings()
    agent = RagAgent(settings=settings)
    pipeline = IngestionPipeline(embedder=agent.nodes.embedder, store=agent.nodes.store)

    if agent.nodes.store.count() == 0:
        corpus_dir = Path(settings.corpus_dir)
        download_corpus(corpus_dir)
        pipeline.ingest_directory(corpus_dir)
        logger.info("space_corpus_ingested", doc_count=agent.nodes.store.count())

    return agent


agent = build_agent()


@spaces.GPU
def _zerogpu_marker() -> None:
    """Declare ZeroGPU compatibility without requiring GPU for this app."""
    return None


def answer_question(
    question: str, api_key: str, top_k: str | int
) -> tuple[str, list[dict], dict]:
    """Run one question through the existing agent and format its trace."""
    if not question or not question.strip():
        return "Please enter a question.", [], {}
    api_key = (api_key or "").strip()
    if not api_key:
        return (
            "Enter your Groq API key to run a query. It is required for this hosted demo.",
            [],
            {},
        )

    try:
        retrieval_depth = int(top_k)
    except (TypeError, ValueError):
        retrieval_depth = 4
    retrieval_depth = max(1, min(retrieval_depth, 20))
    result = agent.run(question.strip(), top_k=retrieval_depth, api_key=api_key)
    trace = {
        "route": result["route_taken"],
        "attempts": result["attempts"],
        "grounded": result["grounded"],
        "abstained": result["abstained"],
    }
    return result["answer"], result["sources"], trace


with gr.Blocks(title="Agentic RAG") as demo:
    gr.Markdown(
        """
# Agentic RAG

Explore a small, curated knowledge base of five foundational AI research papers:
**Attention Is All You Need** (Transformers), **BERT** (language pretraining),
**Retrieval-Augmented Generation (RAG)**, **Chain-of-Thought Prompting**, and
**LoRA** (parameter-efficient fine-tuning). The papers are indexed as local
embeddings; your question is searched against them and answers include source
passages.

### Questions to try
- What problem does LoRA solve, and how does it reduce trainable parameters?
- How does BERT differ from the original Transformer encoder-decoder?
- How does retrieval-augmented generation combine a retriever and a generator?
- Why does chain-of-thought prompting help with multi-step reasoning?
- What are the key components of the Transformer architecture?

The pipeline screens for unsafe input, routes questions, retrieves and reranks
passages, checks relevance and answer grounding, and abstains when evidence is weak.
"""
    )
    gr.Markdown(
        "**Bring your own key:** Enter a Groq API key for each query. The key is "
        "used for that request only and is not written to this app's storage or logs. "
        "It is sent to this hosted app and used to authenticate requests to Groq."
    )
    with gr.Row():
        question = gr.Textbox(
            label="Question",
            placeholder="What problem does LoRA address?",
            scale=4,
        )
        api_key = gr.Textbox(
            label="Your Groq API key",
            placeholder="gsk_...",
            type="password",
            scale=3,
        )
        top_k = gr.Textbox(value="4", label="Top-k", scale=1)
    submit = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    sources = gr.JSON(label="Sources")
    trace = gr.JSON(label="Decision trace")

    submit.click(
        answer_question, inputs=[question, api_key, top_k], outputs=[answer, sources, trace]
    )
    question.submit(
        answer_question, inputs=[question, api_key, top_k], outputs=[answer, sources, trace]
    )


if __name__ == "__main__":
    demo.launch()
