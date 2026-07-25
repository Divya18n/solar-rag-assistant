# ☀️ Solar Feasibility Assistant — RAG-Powered Advisory Tool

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
