# Gas Storage Contract Analyzer

Production RAG chatbot for European gas storage contracts.
Accessible via any browser on your office network at `http://<server-ip>:8000`.

## 10-improvement pipeline

### Batch 1 — original

| # | Improvement | Location |
|---|---|---|
| 1 | Parent-child chunking by Article/Annex | `document_processor.py` |
| 2 | Hybrid search: BGE dense + BM25 sparse + RRF fusion | `rag_engine.py` |
| 3 | HyDE query expansion (Claude Haiku) | `rag_engine._hyde_generate()` |
| 4 | Cross-encoder re-ranking (ms-marco-MiniLM-L-6-v2) | `rag_engine._rerank()` |
| 5 | Structured metadata indexing + typed JSON extraction | `rag_engine.extract_structured_params()` |

### Batch 2 — new (this release)

| # | Improvement | Location |
|---|---|---|
| 6 | Multi-query expansion — 3 paraphrases merged via RRF | `rag_engine._multi_query()` |
| 7 | Lost-in-middle fix — best chunks at context edges | `rag_engine._lost_in_middle_order()` |
| 8 | Entity memory / contract facts cache | `ContractFactsCache` class |
| 9 | Contextual compression — strip boilerplate per chunk | `rag_engine._compress_chunk()` |
| 10 | REGENT version-aware retrieval — prefer 2026 over 2021 | `rag_engine._version_boost()` |

## Full query pipeline (per request)

```
User question
      |
      |-> 1. HyDE -----------> hypothetical contract clause (Haiku)
      |
      |-> 2. Multi-query -----> 3 paraphrases with different vocabulary (Haiku)
      |
      |-> 3. Hybrid search ---> dense(HyDE) + dense(paraphrases) + BM25(question)
      |
      |-> 4. RRF fusion ------> merge all result lists by reciprocal rank
      |
      |-> 5. Version boost ---> +30% score for REGENT 2026 on regulatory queries
      |
      |-> 6. Parent fetch ----> swap child snippets -> full Article/Annex texts
      |
      |-> 7. Cross-encoder ---> joint query+passage re-ranking, keep top 6
      |
      |-> 8. Compression -----> Haiku strips boilerplate, keeps numbers/formulas
      |
      |-> 9. Lost-in-middle --> reorder: best chunks at position [0] and [-1]
      |
      |-> 10. Entity memory --> inject confirmed session facts into context
      |
      +-> 11. Generation -----> Claude Sonnet -> answer + QUANT PARAMS JSON block
                |
                +-> 12. Cache update -- Haiku extracts new facts into session dict
```

## Prerequisites

- Docker + Docker Compose
- Anthropic API key
- Internet required only during `docker-compose build` (ML models baked into image)
- Fully air-gapped at runtime

## Quickstart

```bash
git clone https://github.com/ashk-mit/gas-storage-rag
cd gas-storage-rag
export ANTHROPIC_API_KEY=sk-ant-...
docker-compose build   # ~10 min first time
docker-compose up -d
open http://localhost:8000
```

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | /api/health | Health check |
| POST | /api/upload | Upload and index a PDF contract |
| POST | /api/chat | Query via full 10-improvement pipeline |
| POST | /api/summary | Extract all structured parameters as typed JSON |
| GET | /api/session-facts/{doc_id} | Export confirmed session facts for quant model |

## Entity memory — quant model integration

After a conversation session, call the session-facts endpoint to get all
confirmed parameters as clean JSON ready for Monte Carlo model ingestion:

```bash
curl http://localhost:8000/api/session-facts/<doc_id>
```

Response:
```json
{
  "doc_id": "abc123",
  "confirmed_facts": {
    "firm_injection_rate_kwh_h": "8438 kWh/h",
    "firm_withdrawal_rate_kwh_h": "8901 kWh/h",
    "working_gas_volume_kwh": "27130912 kWh",
    "excess_withdrawal_tariff": "3.9 ct/(kWh/h)/d"
  },
  "count": 4
}
```

## Configuration

| Env variable | Default | Description |
|---|---|---|
| ANTHROPIC_API_KEY | required | Anthropic API key |
| CHROMA_PATH | /data/chroma | ChromaDB persistence path |
| EMBED_MODEL | BAAI/bge-small-en-v1.5 | Sentence-transformer model |
| RERANK_MODEL | cross-encoder/ms-marco-MiniLM-L-6-v2 | Cross-encoder model |

## Notes

- ChromaDB data persists in the chroma_data Docker volume across restarts
- Same PDF (detected by MD5) skips re-indexing on re-upload
- REGENT version tagging happens at ingestion — older contracts automatically
  de-prioritised on regulatory queries once REGENT 2026 contracts are indexed
