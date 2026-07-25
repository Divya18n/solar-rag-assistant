"""
Retrieval + generation chain for the Solar Feasibility Assistant.

This module wires together:
  - a Chroma retriever over the embeddings built by src/ingest.py
  - a prompt template that forces the LLM to answer strictly from retrieved
    context, cite sources, and admit when the context is insufficient
  - a swappable chat-model backend, chosen at runtime from whichever API key
    is present in the environment (keeps the project runnable on a free tier
    without hard-coding a single paid provider)

Public entry point: get_answer(question) -> AnswerResult
"""

import os
from dataclasses import dataclass, field
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src import config


@dataclass
class SourceChunk:
    source: str
    page: int
    snippet: str


@dataclass
class AnswerResult:
    answer: str
    sources: List[SourceChunk] = field(default_factory=list)


# --------------------------------------------------------------------------
# Vector store / retriever
# --------------------------------------------------------------------------

_vector_store_cache = None


def get_vector_store() -> Chroma:
    """Load the persisted Chroma collection (cached across calls in one process)."""
    global _vector_store_cache
    if _vector_store_cache is not None:
        return _vector_store_cache

    if not config.VECTOR_DB_DIR.exists():
        raise FileNotFoundError(
            "No vector store found. Run `python -m src.ingest` first to build the "
            "knowledge base from the PDFs in data/sample_docs."
        )

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
    _vector_store_cache = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.VECTOR_DB_DIR),
    )
    return _vector_store_cache


def get_retriever(k: int = None):
    vector_store = get_vector_store()
    search_kwargs = {"k": k or config.TOP_K}
    return vector_store.as_retriever(search_kwargs=search_kwargs)


# --------------------------------------------------------------------------
# Chat model selection
# --------------------------------------------------------------------------

def get_chat_model():
    """Pick a chat model backend based on whichever API key is configured.

    Supports OpenAI and Groq out of the box (both have LangChain integrations
    with an identical .invoke() interface), and falls back to a local
    HuggingFace text-generation pipeline if no external API key is set - so
    the project can run fully offline / for free during a demo.
    """
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=config.DEFAULT_TEMPERATURE,
                           max_tokens=config.MAX_OUTPUT_TOKENS)

    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.1-8b-instant", temperature=config.DEFAULT_TEMPERATURE,
                         max_tokens=config.MAX_OUTPUT_TOKENS)

    # Offline fallback: a small local HuggingFace instruction model.
    from langchain_huggingface import HuggingFacePipeline
    from transformers import pipeline

    hf_pipeline = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=config.MAX_OUTPUT_TOKENS,
        temperature=max(config.DEFAULT_TEMPERATURE, 0.01),
    )
    return HuggingFacePipeline(pipeline=hf_pipeline)


# --------------------------------------------------------------------------
# Prompt + chain assembly
# --------------------------------------------------------------------------

def _format_docs_for_prompt(docs) -> str:
    """Turn retrieved chunks into a labeled context block the model can cite from."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown source")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[Source {i}: {source}, page {page}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def get_answer(question: str, k: int = None) -> AnswerResult:
    """Run the full RAG pipeline for a single question and return a grounded answer."""
    retriever = get_retriever(k=k)
    docs = retriever.invoke(question)

    if not docs:
        return AnswerResult(
            answer=(
                "I don't have enough information in the knowledge base to answer that. "
                "Please try rephrasing your question, or consult a certified local solar "
                "installer or your state DISCOM for site-specific guidance."
            ),
            sources=[],
        )

    context_text = _format_docs_for_prompt(docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", config.SYSTEM_PROMPT),
            ("human", config.USER_PROMPT_TEMPLATE),
        ]
    )
    chat_model = get_chat_model()
    parser = StrOutputParser()

    rendered_prompt = prompt.invoke({"context": context_text, "question": question})
    raw_response = chat_model.invoke(rendered_prompt)
    answer_text = parser.invoke(raw_response)

    sources = [
        SourceChunk(
            source=doc.metadata.get("source", "unknown"),
            page=doc.metadata.get("page", 0),
            snippet=doc.page_content[:220].strip() + ("..." if len(doc.page_content) > 220 else ""),
        )
        for doc in docs
    ]

    return AnswerResult(answer=answer_text, sources=sources)


if __name__ == "__main__":
    import argparse

    parser_cli = argparse.ArgumentParser(description="Query the Solar Feasibility Assistant from the CLI.")
    parser_cli.add_argument("question", type=str, help="Question to ask the assistant")
    args = parser_cli.parse_args()

    result = get_answer(args.question)
    print("\n=== Answer ===")
    print(result.answer)
    print("\n=== Sources ===")
    for s in result.sources:
        print(f"- {s.source} (page {s.page}): {s.snippet}")
