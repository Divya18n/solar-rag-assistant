# ☀️ Solar Feasibility Assistant — RAG-Powered Advisory Tool

A Retrieval-Augmented Generation (RAG) assistant that advises rural and semi-urban users on
solar adoption feasibility — roof suitability, system sizing, subsidies, costs, and expected
regional performance. Built for the **1M1B – IBM SkillsBuild Internship**.

The assistant is deliberately grounded: every answer is generated **only** from a curated
knowledge base of feasibility guides, subsidy documents, and regional solar data, with source
citations attached — so it never invents prices, subsidy amounts, or technical figures.

---

## Why this project

Rural and semi-urban households are one of the biggest under-served audiences for solar
adoption advice. They often can't easily access a certified installer for a quick feasibility
question, and generic chatbots tend to hallucinate subsidy figures or technical specs that
don't hold up. This project explores whether a small, tightly-scoped RAG system — grounded in
a fixed set of trustworthy documents — can safely fill that gap as a first-line informational
tool (not a replacement for a professional site survey).

## Features

- 📄 **PDF ingestion pipeline** — extracts text page-by-page with PyMuPDF, preserving source
  file name and page number as metadata for later citation.
- ✂️ **Recursive chunking** — splits long passages into overlapping, semantically coherent
  chunks (paragraph → sentence → word fallback) sized for retrieval quality.
- 🧠 **HuggingFace embeddings** — `all-MiniLM-L6-v2` sentence embeddings, fast enough to run
  on CPU with no paid API required.
- 🗄️ **ChromaDB vector storage** — a persisted local vector store, so the knowledge base only
  needs to be built once.
- 🔗 **LangChain retrieval + generation chain** — retrieves the top-k relevant chunks and
  feeds them to an LLM behind a strict, context-grounded prompt.
- 🎯 **Hallucination-resistant prompting** — the system prompt explicitly forbids answering
  outside the retrieved context and requires the model to say "I don't have enough
  information" rather than guess.
- 🔌 **Swappable LLM backend** — works with OpenAI or Groq if an API key is set, and falls
  back to a local HuggingFace model (`flan-t5-base`) so the whole project can run for free.
- 💬 **Interactive Streamlit UI** — chat interface with example prompts, adjustable retrieval
  depth, and an expandable "sources used" panel under every answer.

## Architecture

```
                     ┌─────────────────────────┐
                     │   PDF source documents   │
                     │   (data/sample_docs/*)   │
                     └────────────┬─────────────┘
                                  │  PyMuPDF (page-level extraction)
                                  ▼
                     ┌─────────────────────────┐
                     │  Recursive text splitter │
                     │  (chunk_size=800, overlap│
                     │   =120, para→sent→word)  │
                     └────────────┬─────────────┘
                                  │  HuggingFace embeddings
                                  ▼                              INGESTION
                     ┌─────────────────────────┐              (src/ingest.py)
                     │   ChromaDB vector store  │            ───────────────
                     │   (data/chroma_db/)      │
                     └────────────┬─────────────┘
                                  │
════════════════════════════════ │ ═══════════════════════════════════════
                                  │                              QUERY TIME
                                  ▼                           (src/rag_chain.py)
                     ┌─────────────────────────┐
        user query ─▶│   Similarity retriever   │
                     │        (top-k=4)         │
                     └────────────┬─────────────┘
                                  │  labeled context blocks
                                  ▼
                     ┌─────────────────────────┐# ☀️ Solar Feasibility Assistant — RAG-Powered Advisory Tool

A Retrieval-Augmented Generation (RAG) assistant that advises rural and semi-urban users on
solar adoption feasibility — roof suitability, system sizing, subsidies, costs, and expected
regional performance.

**Author:** Divya Sri Srikaram — B.Tech, 4th Year
*An independent project — designed, built, and documented solo.*

The assistant is deliberately grounded: every answer is generated **only** from a curated
knowledge base of feasibility guides, subsidy documents, and regional solar data, with source
citations attached — so it never invents prices, subsidy amounts, or technical figures.

---

## Why this project

Rural and semi-urban households are one of the biggest under-served audiences for solar
adoption advice. They often can't easily access a certified installer for a quick feasibility
question, and generic chatbots tend to hallucinate subsidy figures or technical specs that
don't hold up. This project explores whether a small, tightly-scoped RAG system — grounded in
a fixed set of trustworthy documents — can safely fill that gap as a first-line informational
tool (not a replacement for a professional site survey).

## Features

- 📄 **PDF ingestion pipeline** — extracts text page-by-page with PyMuPDF, preserving source
  file name and page number as metadata for later citation.
- ✂️ **Recursive chunking** — splits long passages into overlapping, semantically coherent
  chunks (paragraph → sentence → word fallback) sized for retrieval quality.
- 🧠 **HuggingFace embeddings** — `all-MiniLM-L6-v2` sentence embeddings, fast enough to run
  on CPU with no paid API required.
- 🗄️ **ChromaDB vector storage** — a persisted local vector store, so the knowledge base only
  needs to be built once.
- 🔗 **LangChain retrieval + generation chain** — retrieves the top-k relevant chunks and
  feeds them to an LLM behind a strict, context-grounded prompt.
- 🎯 **Hallucination-resistant prompting** — the system prompt explicitly forbids answering
  outside the retrieved context and requires the model to say "I don't have enough
  information" rather than guess.
- 🔌 **Swappable LLM backend** — works with OpenAI or Groq if an API key is set, and falls
  back to a local HuggingFace model (`flan-t5-base`) so the whole project can run for free.
- 💬 **Interactive Streamlit UI** — chat interface with example prompts, adjustable retrieval
  depth, and an expandable "sources used" panel under every answer.

## Architecture
                     │  Grounded system prompt  │
                     │  + LangChain chat model  │
                     │  (OpenAI / Groq / local) │
                     └────────────┬─────────────┘
                                  │
                                  ▼
                     ┌─────────────────────────┐
                     │  Answer + cited sources  │
                     │     (app.py / Streamlit) │
                     └─────────────────────────┘
```

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| PDF parsing | PyMuPDF (`fitz`) |
| Chunking / orchestration | LangChain |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB |
| Generation model | OpenAI or Groq (if configured) → local `flan-t5-base` fallback |
| Interface | Streamlit |

## Project structure

```
solar-feasibility-assistant/
├── app.py                     # Streamlit interface
├── requirements.txt
├── .env.example                # optional LLM API keys
├── src/
│   ├── config.py               # paths, chunking/retrieval params, prompts
│   ├── ingest.py                # PDF → chunks → embeddings → ChromaDB
│   └── rag_chain.py             # retriever + grounded prompt + LLM chain
├── data/
│   ├── sample_docs/             # source PDFs (feasibility, subsidies, regional data)
│   └── chroma_db/                # persisted vector store (generated, gitignored)
└── tests/
    └── test_ingest.py           # sanity tests for extraction & chunking
```

## Getting started

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Optional) Configure an LLM provider

Copy `.env.example` to `.env` and add an OpenAI or Groq API key:

```bash
cp .env.example .env
# then edit .env and set OPENAI_API_KEY or GROQ_API_KEY
```

If you skip this step, the app automatically falls back to a local HuggingFace model
(`google/flan-t5-base`) so it still runs — no API key required, though answers will be
simpler than a hosted model would produce.

### 3. Build the knowledge base

The repo ships with three sample PDFs covering feasibility basics, subsidies/costs, and
regional irradiance data. Run the ingestion pipeline once to build the vector store:

```bash
python -m src.ingest
```

To use your own source material instead, drop additional PDFs into `data/sample_docs/` and
re-run the command above (it rebuilds the collection from scratch each time).

### 4. Launch the app

```bash
streamlit run app.py
```

### 5. (Optional) Query from the command line

```bash
python -m src.rag_chain "What subsidy can I get for a 3 kW rooftop system?"
```

### Running tests

```bash
pytest tests/
```

## Prompt design notes

The system prompt (`src/config.py`) is written to minimize hallucination in a few concrete
ways:

- It explicitly instructs the model to answer **only** from the provided context block.
- It requires an explicit "I don't have enough information" response when context is
  insufficient, rather than allowing the model to fill gaps with plausible-sounding guesses.
- It asks the model to reference which source document supported each claim.
- Generation temperature is kept low (`0.1`) to favor deterministic, literal answers over
  creative phrasing.
- The retriever returns `k=4` chunks by default (adjustable in the UI) — the "sources used"
  panel makes retrieval transparent so users can verify claims themselves.

## Known limitations

- The sample knowledge base is illustrative, not an authoritative or exhaustive source of
  current subsidy rates — real-world deployment would need a maintained, verified document
  set kept current with policy changes.
- The local fallback model (`flan-t5-base`) produces noticeably weaker answers than a hosted
  LLM; it exists purely so the project can run without any paid API.
- Regional irradiance figures are averages and explicitly flagged in the source documents as
  indicative — the assistant is designed to recommend a professional site survey for final
  decisions, not to replace one.

## Future improvements

- Add a feedback loop (thumbs up/down) to flag answers for review.
- Support multilingual queries for wider rural accessibility.
- Add a lightweight cost/subsidy calculator widget alongside the chat interface.
- Swap in a reranker (e.g. cross-encoder) before generation for higher precision retrieval.

## Acknowledgements

Developed as part of the **1M1B (1 Million for 1 Billion) – IBM SkillsBuild Internship**.
