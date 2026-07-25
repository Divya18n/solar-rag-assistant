"""
Ingestion pipeline for the Solar Feasibility Assistant.

Pipeline stages:
    1. Extract text from every PDF in data/sample_docs using PyMuPDF (fitz).
    2. Split extracted text into overlapping chunks with a recursive
       character splitter (keeps paragraphs/sentences intact where possible).
    3. Embed each chunk with a HuggingFace sentence-transformer model.
    4. Persist chunks + embeddings + metadata into a local ChromaDB collection.

Run directly to (re)build the vector store from scratch:
    python -m src.ingest
"""

import sys
import shutil
from pathlib import Path
from typing import List
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from src import config


def extract_text_from_pdf(pdf_path: Path) -> List[Document]:
    """Extract per-page text from a PDF using PyMuPDF.

    Each page becomes its own LangChain Document so page-level metadata
    (source file name, page number) survives into the vector store and can
    be surfaced later as a citation.
    """
    documents = []
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                    },
                )
            )
    return documents


def load_all_documents(source_dir: Path) -> List[Document]:
    """Load every PDF under source_dir into a flat list of page-level Documents."""
    pdf_paths = sorted(source_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDF files found in {source_dir}. Add source PDFs before running ingestion."
        )

    all_documents: List[Document] = []
    for pdf_path in pdf_paths:
        print(f"  extracting: {pdf_path.name}")
        all_documents.extend(extract_text_from_pdf(pdf_path))

    return all_documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """Recursively split page-level documents into retrieval-sized chunks.

    RecursiveCharacterTextSplitter tries paragraph breaks first, then
    sentence breaks, then words, so chunks stay as semantically coherent
    as possible while respecting the target chunk size.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # Give each chunk a stable, human-readable id: <source>-p<page>-c<index>
    seen_counts = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", 0)
        key = f"{source}-p{page}"
        seen_counts[key] = seen_counts.get(key, 0) + 1
        chunk.metadata["chunk_id"] = f"{key}-c{seen_counts[key]}"

    return chunks


def build_vector_store(chunks: List[Document], rebuild: bool = True) -> Chroma:
    """Embed chunks and persist them into a local ChromaDB collection."""
    if rebuild and config.VECTOR_DB_DIR.exists():
        print(f"  removing existing vector store at {config.VECTOR_DB_DIR}")
        shutil.rmtree(config.VECTOR_DB_DIR)
    config.VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  loading embedding model: {config.EMBEDDING_MODEL_NAME}")
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)

    print(f"  embedding {len(chunks)} chunks and writing to ChromaDB...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(config.VECTOR_DB_DIR),
    )
    return vector_store


def run_ingestion(source_dir: Path = None, rebuild: bool = True) -> int:
    """Full ingestion pipeline entry point. Returns number of chunks indexed."""
    source_dir = source_dir or config.SOURCE_DOCS_DIR

    print(f"[1/4] Loading PDFs from {source_dir}")
    documents = load_all_documents(source_dir)
    print(f"      -> {len(documents)} pages extracted")

    print("[2/4] Splitting into chunks")
    chunks = chunk_documents(documents)
    print(f"      -> {len(chunks)} chunks created "
          f"(chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")

    print("[3/4] Building embeddings + ChromaDB vector store")
    build_vector_store(chunks, rebuild=rebuild)

    print("[4/4] Done.")
    print(f"      Vector store persisted at: {config.VECTOR_DB_DIR}")
    return len(chunks)


if __name__ == "__main__":
    try:
        num_chunks = run_ingestion()
        print(f"\nIngestion complete: {num_chunks} chunks indexed.")
    except Exception as exc:  # surface a clean error for CLI use
        print(f"\nIngestion failed: {exc}", file=sys.stderr)
        sys.exit(1)
