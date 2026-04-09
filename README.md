# Gas Storage Contract Analyzer

Production RAG chatbot for European gas storage contracts.
Accessible via any browser on your office network at `http://<server-ip>:8000`.

## What's built in

| Improvement | Component | Location |
|---|---|---|
| Parent-child chunking | `DocumentProcessor._create_parent_child_chunks()` | `document_processor.py` |
| Hybrid search BM25 + dense + RRF | `RAGEngine._rrf_fusion()` | `rag_engine.py` |
| HyDE query expansion | `RAGEngine._hyde_generate()` | `rag_engine.py` |
| Cross-encoder re-ranking | `RAGEngine._rerank()` | `rag_engine.py` |
| Structured metadata indexing | ChromaDB metadata + JSON extraction | `rag_engine.py` |

## Prerequisites

- Docker + Docker Compose installed on a server accessible from your office
- Anthropic API key
- Internet access **only during the `docker-compose build` step** (models are baked into the image)
- At runtime, the container is fully offline-capable

## Quickstart

```bash
# 1. Clone / copy this directory to your server
git clone <your-repo> gas-rag && cd gas-rag

# 2. Set your API key
export ANTHROPIC_API_KEY=sk-ant-...

# 3. Build (downloads ~3 GB of ML models — one-time, ~10 min on first run)
docker-compose build

# 4. Start
docker-compose up -d

# 5. Open in any browser on your network
open http://localhost:8000
# Or from another machine:  http://<server-ip>:8000
```

## Usage

1. **Upload** a gas storage contract PDF (drag & drop or click)
2. **Wait** for indexing (~5–15 seconds depending on contract length)
3. **Chat** — ask any question; use Quick Queries for common extractions
4. **Summary** tab — click to extract all quantitative parameters as structured JSON

## How the RAG pipeline works

```
User question
      │
      ▼
  1. HyDE ──► Generate hypothetical contract clause (Claude Haiku)
      │
      ▼
  2. Hybrid Search
     ├── Dense search on HyDE hypothesis (embedding similarity)
     ├── Dense search on original question
     └── BM25 keyword search on original question
      │
      ▼
  3. RRF Fusion ──► Merge all three result lists by reciprocal rank
      │
      ▼
  4. Parent fetch ──► Swap child snippets → full Article/Annex context
      │
      ▼
  5. Cross-encoder ──► Re-rank top-20 candidates; keep top-5
      │
      ▼
  6. Claude Sonnet ──► Generate answer with quant params JSON block
```

## Configuration

| Env variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | required | Your Anthropic API key |
| `CHROMA_PATH` | `/data/chroma` | ChromaDB persistence path |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformer model |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model |

## Upgrading embedding model

For higher accuracy at the cost of more RAM/CPU:

```bash
# In docker-compose.yml, add to environment:
EMBED_MODEL=BAAI/bge-large-en-v1.5
```

Note: `bge-large` requires ~1.3 GB RAM vs ~130 MB for `bge-small`.

## Extending to a contract portfolio

1. Each uploaded PDF gets its own ChromaDB collection (`doc_{hash}`)
2. Add a `/api/documents` endpoint listing all indexed `doc_id`s
3. Add a selector in the UI to switch between contracts
4. For cross-contract queries, implement a meta-retriever that queries multiple collections and re-ranks across them

## Notes on first startup

The first request after `docker-compose up` loads the ML models into memory (~2–4 seconds).
Subsequent requests are fast (~1–3 seconds total including LLM call).

ChromaDB data persists in the `chroma_data` Docker volume — re-uploading the same PDF is
detected by MD5 hash and skips re-indexing.
