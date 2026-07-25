"""
Central configuration for the Solar Feasibility Assistant.

Keeping every tunable value in one place makes it easy to swap embedding
models, change chunking strategy, or point the app at a different corpus
without touching the ingestion or retrieval logic itself.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SOURCE_DOCS_DIR = DATA_DIR / "sample_docs"          # drop PDFs here to expand the knowledge base
VECTOR_DB_DIR = DATA_DIR / "chroma_db"              # persisted ChromaDB collection

# --- Chunking ------------------------------------------------------------
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 120       # overlap so context isn't lost at chunk boundaries

# --- Embeddings ----------------------------------------------------------
# Small, fast, CPU-friendly sentence embedding model - good default for a
# RAG demo that needs to run without a GPU or paid embedding API.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# --- Vector store ----------------------------------------------------------
COLLECTION_NAME = "solar_feasibility_docs"

# --- Retrieval -------------------------------------------------------------
TOP_K = 4                 # number of chunks retrieved per query
SCORE_THRESHOLD = None    # set a float (0-1) to filter out low-relevance chunks

# --- Generation ------------------------------------------------------------
# The generation model is provider-agnostic in this project: set whichever
# key is available in the environment and the app will pick the matching
# LangChain chat model wrapper. See src/rag_chain.py for the selection logic.
DEFAULT_TEMPERATURE = 0.1   # kept low - we want grounded, factual answers, not creativity
MAX_OUTPUT_TOKENS = 700

# --- Prompting -------------------------------------------------------------
SYSTEM_PROMPT = """You are the Solar Feasibility Assistant, an advisory tool that helps \
rural and semi-urban households and small farmers in India evaluate whether rooftop \
or on-site solar adoption makes sense for them.

STRICT RULES - follow these at all times:
1. Answer ONLY using the information given in the "Context" section below. Do not use \
outside knowledge, do not guess, and do not invent numbers, prices, subsidy amounts, or \
technical specifications that are not present in the context.
2. If the context does not contain enough information to answer the question, say so \
plainly and suggest what information the user could provide or where they might get an \
authoritative answer (e.g. "a certified local installer" or "your state DISCOM"). Do not \
fabricate a plausible-sounding answer.
3. Every factual claim, number, or recommendation you give must be traceable to the \
provided context. When useful, briefly mention which document/topic the information came \
from (e.g. "According to the subsidy guidelines...").
4. Keep the tone simple, respectful, and practical - the audience may not have a technical \
background. Avoid jargon where possible, or explain it briefly when first used.
5. Never present your answer as a substitute for a professional site survey or a certified \
installer's quote for final decisions; you are an informational aid, not the final word.

Context:
{context}
"""

USER_PROMPT_TEMPLATE = """Question: {question}

Answer using only the context above. Cite the relevant source document name(s) in your \
answer. If the context is insufficient, say so explicitly instead of guessing."""
