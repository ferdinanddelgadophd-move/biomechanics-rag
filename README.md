# Biomechanics Research RAG System

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Anthropic](https://img.shields.io/badge/Anthropic-Claude_API-D4A574?style=flat&logo=anthropic&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-FF6F61?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

A retrieval-augmented generation (RAG) system for querying biomechanics research literature. Drop your PDF research papers into a folder, ingest them into a vector database, and ask natural language questions — the system retrieves relevant passages and generates cited answers using Claude.

> Part of my portfolio at [ferdinanddelgadophd-move.github.io](https://ferdinanddelgadophd-move.github.io)

---

## Features

- **PDF Ingestion Pipeline** — Extracts text from research PDFs, splits into overlapping chunks, embeds, and stores in a persistent vector database
- **Smart Change Detection** — Tracks file hashes to skip unchanged documents on re-ingestion; automatically replaces chunks when a file is updated
- **Semantic Search** — Uses ChromaDB with cosine similarity to retrieve the most relevant passages for any question
- **Cited Answers** — Claude generates responses grounded in the retrieved text, citing specific source documents and page numbers
- **Streaming Output** — Answers stream to the terminal in real time
- **Interactive & Single-Query Modes** — Use interactively for exploration or pass a single question via command line

---

## Architecture

```
research_documents/          # Your PDF files go here
        |
        v
  [PDF Text Extraction]     # pdfplumber extracts text page-by-page
        |
        v
  [Chunking Engine]          # Overlapping chunks with sentence-boundary detection
        |
        v
  [ChromaDB Vector Store]   # Persistent local storage with cosine similarity
        |
        v
  [Semantic Retrieval]       # Top-K most relevant chunks for a query
        |
        v
  [Claude API]               # Generates cited, grounded answers
        |
        v
  [Streamed Response]        # Real-time answer with source citations
```

---

## Installation

### Prerequisites

- Python 3.10 or higher
- An [Anthropic API key](https://console.anthropic.com/)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/ferdinanddelgadophd-move/biomechanics-rag.git
   cd biomechanics-rag
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your API key**

   Copy the example environment file and add your key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and replace `your-api-key-here` with your actual Anthropic API key:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

   Alternatively, set it as an environment variable:
   ```bash
   # Linux / macOS
   export ANTHROPIC_API_KEY=sk-ant-...

   # Windows (Command Prompt)
   set ANTHROPIC_API_KEY=sk-ant-...
   ```

4. **Add your research PDFs**

   Place your biomechanics research PDF files into the `research_documents/` folder.

---

## Usage

### Ingest Documents

Process all PDFs in `research_documents/` and store them in the vector database:

```bash
python rag_research.py --ingest
```

Output:
```
Found 2 PDF file(s) in research_documents/

  [ingest] biomechanics_textbook.pdf ...
    Extracted 887 pages, 1,488,958 characters
    Created 2153 chunks
  [ingest] human_movement.pdf ...
    Extracted 486 pages, 1,751,654 characters
    Created 2368 chunks

Done: 2 ingested, 0 skipped, 4521 total chunks in database.
```

Re-running `--ingest` safely skips unchanged files:
```
  [skip] biomechanics_textbook.pdf (unchanged)
  [skip] human_movement.pdf (unchanged)
```

### Query (Interactive Mode)

Start an interactive session to ask multiple questions:

```bash
python rag_research.py
```

```
============================================================
  Biomechanics Research RAG System
============================================================
Type your question and press Enter.
Type 'quit' to exit.

Q: What forces act on the knee joint during walking?
```

### Query (Single Question)

Ask a single question from the command line:

```bash
python rag_research.py -q "What is Wolff's law and how does it relate to bone remodeling?"
```

---

## Example

```
Q: What are the primary forces acting on the knee during gait?

Retrieved 8 chunks from 2 source(s):
  - biomechanics_textbook.pdf (pages: 214, 215, 218)
  - human_movement.pdf (pages: 312, 315)

============================================================
During gait, the knee joint experiences several primary forces...

[Answer with citations to specific documents and page numbers]
============================================================

Sources used:
  - biomechanics_textbook.pdf (pages: 214, 215, 218)
  - human_movement.pdf (pages: 312, 315)
```

<!-- TODO: Add actual screenshot -->
<!-- ![Example Query](docs/example_query.png) -->

---

## Configuration

Key parameters can be adjusted at the top of `rag_research.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL` | `claude-opus-4-6` | Claude model for answer generation (env: `RAG_MODEL`) |
| `CHUNK_SIZE` | `1000` | Target characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Character overlap between adjacent chunks |
| `TOP_K` | `8` | Number of chunks retrieved per query |

To use a more cost-effective model, set the environment variable:
```bash
export RAG_MODEL=claude-sonnet-4-5
```

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Language | Python 3.10+ | Core application |
| Vector DB | ChromaDB | Local persistent vector storage with cosine similarity |
| Embeddings | all-MiniLM-L6-v2 | ChromaDB default sentence transformer |
| LLM | Anthropic Claude API | Answer generation with citations |
| PDF Parsing | pdfplumber | Text extraction from PDF documents |

---

## Project Structure

```
biomechanics-rag/
  rag_research.py            # Main application script
  requirements.txt           # Python dependencies
  .env.example               # API key template
  .gitignore                 # Excludes database, PDFs, and secrets
  README.md                  # This file
  research_documents/        # Place your PDF files here (gitignored)
```

Generated at runtime (gitignored):
```
  chroma_db/                 # ChromaDB persistent storage
  ingestion_manifest.json    # Tracks ingested files and their hashes
```

---

## Limitations

- **Text-based PDFs only** — Scanned/image-based PDFs require OCR (not yet implemented)
- **No cross-document reasoning** — Answers are based on retrieved chunks, not full documents
- **English-focused** — Embedding model and prompts are optimized for English text

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Author

**Ferdinand Delgado, PhD**
- Portfolio: [ferdinanddelgadophd-move.github.io](https://ferdinanddelgadophd-move.github.io)
- GitHub: [@ferdinanddelgadophd-move](https://github.com/ferdinanddelgadophd-move)
