#!/usr/bin/env python3
"""
Biomechanics Research RAG System
=================================
A retrieval-augmented generation (RAG) system for querying biomechanics
research literature using ChromaDB for vector storage and Anthropic's
Claude API for response generation.

Usage:
    python rag_research.py --ingest       Ingest PDFs from research_documents/
    python rag_research.py                Interactive query mode
    python rag_research.py -q "question"  Single question mode

Environment:
    ANTHROPIC_API_KEY    Your Anthropic API key (required for queries)

Author: Ferdinand Delgado, PhD
Portfolio: https://ferdinanddelgadophd-move.github.io
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import anthropic
import chromadb
import pdfplumber
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

# ============================================================================
# Configuration
# ============================================================================

SCRIPT_DIR = Path(__file__).parent.resolve()
RESEARCH_DIR = SCRIPT_DIR / "research_documents"   # Drop your PDFs here
CHROMA_DIR = SCRIPT_DIR / "chroma_db"               # Persistent vector store
MANIFEST_FILE = SCRIPT_DIR / "ingestion_manifest.json"  # Tracks ingested files
COLLECTION_NAME = "biomechanics_research"

# Model configuration — change to "claude-sonnet-4-5" for lower-cost queries
MODEL = os.getenv("RAG_MODEL", "claude-opus-4-6")

# Chunking parameters
CHUNK_SIZE = 1000       # Target characters per chunk
CHUNK_OVERLAP = 200     # Overlap between adjacent chunks for context continuity

# Retrieval parameters
TOP_K = 8               # Number of chunks to retrieve per query


# ============================================================================
# Document Tracking
# ============================================================================

def get_file_hash(filepath: Path) -> str:
    """Compute SHA-256 hash of a file for change detection.

    Used to determine if a PDF has been modified since last ingestion,
    avoiding unnecessary re-processing of unchanged documents.

    Args:
        filepath: Path to the file to hash.

    Returns:
        Hex string of the SHA-256 hash.
    """
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    """Load the ingestion manifest from disk.

    The manifest tracks which files have been ingested, their hashes,
    and the IDs of their chunks in ChromaDB.

    Returns:
        Dictionary mapping filenames to their ingestion metadata.
    """
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_manifest(manifest: dict) -> None:
    """Persist the ingestion manifest to disk.

    Args:
        manifest: Dictionary mapping filenames to ingestion metadata.
    """
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


# ============================================================================
# PDF Processing
# ============================================================================

def extract_text_from_pdf(filepath: Path) -> list[dict]:
    """Extract text content from a PDF file, page by page.

    Uses pdfplumber for text extraction. Note: scanned PDFs (image-based)
    will not yield text — OCR support would be needed for those.

    Args:
        filepath: Path to the PDF file.

    Returns:
        List of dicts with 'page' (int) and 'text' (str) keys.
    """
    pages = []
    with pdfplumber.open(filepath) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                pages.append({"page": i, "text": text})
    return pages


def chunk_text(pages: list[dict], source: str) -> list[dict]:
    """Split extracted page text into overlapping chunks with metadata.

    Chunks are created with a target size and overlap to preserve context
    across chunk boundaries. The algorithm attempts to break at sentence
    or line boundaries for cleaner text segments.

    Args:
        pages: List of page dicts from extract_text_from_pdf().
        source: Source filename for metadata attribution.

    Returns:
        List of chunk dicts containing 'text', 'source', 'page', and
        'chunk_index' keys.
    """
    chunks = []
    chunk_idx = 0

    for page_info in pages:
        text = page_info["text"]
        page_num = page_info["page"]
        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            fragment = text[start:end]

            # Try to break at a sentence or line boundary for cleaner chunks
            if end < len(text):
                last_period = fragment.rfind(". ")
                last_newline = fragment.rfind("\n")
                break_at = max(last_period, last_newline)
                # Only use the boundary if we keep at least 30% of the chunk
                if break_at > CHUNK_SIZE * 0.3:
                    end = start + break_at + 1
                    fragment = text[start:end]

            stripped = fragment.strip()
            if stripped:
                chunks.append({
                    "text": stripped,
                    "source": source,
                    "page": page_num,
                    "chunk_index": chunk_idx,
                })
                chunk_idx += 1

            # Advance with overlap to maintain context continuity
            start = end - CHUNK_OVERLAP
            if start < 0:
                start = 0
            # Avoid infinite loop on very small remaining text
            if end >= len(text):
                break

    return chunks


# ============================================================================
# Ingestion Pipeline
# ============================================================================

def ingest_documents() -> None:
    """Ingest all PDFs from the research_documents folder into ChromaDB.

    This function:
    1. Scans research_documents/ for PDF files
    2. Checks each file's hash against the manifest to skip unchanged files
    3. Extracts text using pdfplumber
    4. Chunks the text with overlapping windows
    5. Embeds and stores chunks in ChromaDB (using default embeddings)
    6. Updates the manifest to track ingested files

    Re-running this command is safe — unchanged files are skipped, and
    modified files have their old chunks replaced.
    """
    # Ensure the research documents folder exists
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(RESEARCH_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in: {RESEARCH_DIR}")
        print("Place your research PDFs there and run again.")
        return

    print(f"Found {len(pdf_files)} PDF file(s) in {RESEARCH_DIR}\n")

    manifest = load_manifest()

    # Initialize ChromaDB with persistent storage and cosine similarity
    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = db.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ingested = 0
    skipped = 0

    for pdf_path in pdf_files:
        filename = pdf_path.name
        file_hash = get_file_hash(pdf_path)

        # Skip files that haven't changed since last ingestion
        if filename in manifest and manifest[filename]["hash"] == file_hash:
            print(f"  [skip] {filename} (unchanged)")
            skipped += 1
            continue

        print(f"  [ingest] {filename} ...")

        # If re-ingesting a modified file, remove its old chunks first
        if filename in manifest:
            old_ids = manifest[filename].get("chunk_ids", [])
            if old_ids:
                for i in range(0, len(old_ids), 500):
                    collection.delete(ids=old_ids[i:i + 500])
                print(f"    Removed {len(old_ids)} old chunks")

        # Extract text from PDF
        pages = extract_text_from_pdf(pdf_path)
        if not pages:
            print(f"    Warning: no text extracted (may be a scanned PDF)")
            continue

        total_chars = sum(len(p["text"]) for p in pages)
        print(f"    Extracted {len(pages)} pages, {total_chars:,} characters")

        # Create overlapping chunks
        chunks = chunk_text(pages, filename)
        print(f"    Created {len(chunks)} chunks")

        # Store chunks in ChromaDB (batch to respect API limits)
        ids = [f"{filename}__chunk_{c['chunk_index']}" for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source": c["source"],
                "page": c["page"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ]

        batch_size = 100
        for i in range(0, len(ids), batch_size):
            collection.add(
                ids=ids[i:i + batch_size],
                documents=documents[i:i + batch_size],
                metadatas=metadatas[i:i + batch_size],
            )

        # Update manifest so this file is tracked
        manifest[filename] = {
            "hash": file_hash,
            "chunk_ids": ids,
            "num_chunks": len(chunks),
            "num_pages": len(pages),
        }
        save_manifest(manifest)
        ingested += 1

    print(f"\nDone: {ingested} ingested, {skipped} skipped, "
          f"{collection.count()} total chunks in database.")


# ============================================================================
# Query Pipeline
# ============================================================================

def query_documents(question: str) -> None:
    """Retrieve relevant document chunks and generate an answer with citations.

    This function:
    1. Queries ChromaDB for the most relevant chunks using semantic search
    2. Builds a context window from the retrieved chunks
    3. Sends the context + question to Claude for answer generation
    4. Streams the response with source citations

    Args:
        question: The natural language question to answer.
    """
    # Verify the database exists
    if not CHROMA_DIR.exists():
        print("No database found. Run: python rag_research.py --ingest")
        return

    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        collection = db.get_collection(name=COLLECTION_NAME)
    except Exception:
        print("No documents ingested yet. Run: python rag_research.py --ingest")
        return

    if collection.count() == 0:
        print("Document collection is empty. Run: python rag_research.py --ingest")
        return

    # Retrieve the most relevant chunks via semantic similarity search
    n = min(TOP_K, collection.count())
    results = collection.query(query_texts=[question], n_results=n)

    # Build context with source attribution for each chunk
    context_parts = []
    sources: dict[str, set] = {}  # Maps source filename -> set of page numbers
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        src = meta["source"]
        page = meta.get("page", "?")
        sources.setdefault(src, set()).add(page)
        context_parts.append(f"[Source: {src}, Page {page}]\n{doc}")

    context = "\n\n---\n\n".join(context_parts)

    # Display retrieval summary
    print(f"\nRetrieved {len(context_parts)} chunks from {len(sources)} source(s):")
    for src, pages in sorted(sources.items()):
        page_list = ", ".join(str(p) for p in sorted(pages))
        print(f"  - {src} (pages: {page_list})")
    print()
    print("=" * 60)

    # Generate answer using Claude with streaming
    api_client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var

    system_prompt = (
        "You are a research assistant specializing in biomechanics and "
        "musculoskeletal science. Answer questions based solely on the "
        "provided document excerpts. Always cite your sources by document "
        "name and page number. If the excerpts don't contain sufficient "
        "information, state that clearly. Do not fabricate information "
        "beyond what the sources contain."
    )

    user_message = (
        f"Based on the following excerpts from research documents, "
        f"please answer this question:\n\n"
        f"**Question:** {question}\n\n"
        f"**Document Excerpts:**\n\n{context}\n\n"
        f"Provide a clear, well-structured answer with citations to "
        f"source documents and page numbers."
    )

    # Stream the response for real-time output
    with api_client.messages.stream(
        model=MODEL,
        max_tokens=4096,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print("\n" + "=" * 60)
    print("\nSources used:")
    for src, pages in sorted(sources.items()):
        page_list = ", ".join(str(p) for p in sorted(pages))
        print(f"  - {src} (pages: {page_list})")


# ============================================================================
# Interactive Mode
# ============================================================================

def interactive_query() -> None:
    """Run an interactive question-answering loop.

    Prompts the user for questions and streams answers until the user
    types 'quit', 'exit', or 'q'.
    """
    print("=" * 60)
    print("  Biomechanics Research RAG System")
    print("=" * 60)
    print("Type your question and press Enter.")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        query_documents(question)
        print()


# ============================================================================
# Entry Point
# ============================================================================

def main():
    """Parse command-line arguments and run the appropriate mode."""
    parser = argparse.ArgumentParser(
        description="RAG system for querying biomechanics research PDFs",
        epilog="Example: python rag_research.py -q \"What forces act on the knee during gait?\"",
    )
    parser.add_argument(
        "--ingest", action="store_true",
        help="Ingest PDFs from the research_documents/ folder",
    )
    parser.add_argument(
        "-q", "--query", type=str,
        help="Ask a single question (non-interactive mode)",
    )
    args = parser.parse_args()

    if args.ingest:
        ingest_documents()
    elif args.query:
        query_documents(args.query)
    else:
        interactive_query()


if __name__ == "__main__":
    main()
