"""
rag_engine.py
Production RAG pipeline with 5 highest-leverage improvements:
  1. Parent-child chunking        (in document_processor.py)
  2. Hybrid search  BM25 + dense  (HybridRetriever)
  3. HyDE query expansion         (hyde_generate)
  4. Cross-encoder re-ranking     (CrossEncoder)
  5. Structured metadata indexing (metadata filters + JSON extraction)
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
import anthropic


EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHROMA_PATH = os.environ.get("CHROMA_PATH", "/data/chroma")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

SYSTEM_PROMPT = """You are a European natural gas storage contract analyst.
Your outputs feed directly into quantitative asset valuation models and Monte Carlo simulations.

Rules:
- Quote exact values with full units (e.g. 8,438 kWh/h, 3.9 ct/(kWh/h)/d)
- Write formulas in mathematical notation: IR[%] = WGV[%] × (-2) + 240
- Flag conditional/interruptible rates with ⚠️
- End every numerical answer with a QUANT PARAMS block:
  ```json
  { "param": value, ... }
  ```
- Cite which source chunks you used (e.g. [Source 2])
- Never invent values; if uncertain, say "not found in retrieved context"
"""


class RAGEngine:

    def __init__(self):
        print("[RAG] Loading embedding model…")
        self.embedder = SentenceTransformer(EMBED_MODEL)

        print("[RAG] Loading cross-encoder re-ranker…")
        self.reranker = CrossEncoder(RERANK_MODEL)

        print("[RAG] Connecting to ChromaDB…")
        self.chroma = chromadb.PersistentClient(path=CHROMA_PATH)

        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        # In-memory BM25 indices — keyed by doc_id
        # { doc_id: { "bm25": BM25Okapi, "child_texts": [...], "child_ids": [...] } }
        self._bm25: Dict[str, Dict] = {}

        print("[RAG] Ready.")

    # ------------------------------------------------------------------ #
    #  Indexing                                                            #
    # ------------------------------------------------------------------ #

    def index_document(self, doc_id: str, chunks: List[Dict]) -> int:
        """
        Store parent-child chunks in ChromaDB (dense) and build BM25 index (sparse).
        Parent text is stored in metadata so retrieval always returns full context.
        Returns total child chunks indexed.
        """
        collection = self.chroma.get_or_create_collection(
            name=f"doc_{doc_id}",
            metadata={"hnsw:space": "cosine"},
        )

        child_ids, child_docs, child_embeds, child_metas = [], [], [], []

        for chunk in chunks:
            for i, child in enumerate(chunk["children"]):
                cid = f"{chunk['parent_id']}_c{i:03d}"
                text = child["text"]
                # Truncate parent text to stay within ChromaDB metadata limits
                parent_trunc = chunk["parent_text"][:3000]

                child_ids.append(cid)
                child_docs.append(text)
                child_metas.append(
                    {
                        "parent_id": chunk["parent_id"],
                        "parent_text": parent_trunc,
                        "article": chunk["article"][:200],
                        "clause_type": chunk["clause_type"],
                    }
                )

        if not child_ids:
            return 0

        # Batch embed
        child_embeds = self.embedder.encode(child_docs, show_progress_bar=False).tolist()

        # Upsert in batches of 500 (ChromaDB limit)
        batch = 500
        for start in range(0, len(child_ids), batch):
            sl = slice(start, start + batch)
            collection.upsert(
                ids=child_ids[sl],
                embeddings=child_embeds[sl],
                documents=child_docs[sl],
                metadatas=child_metas[sl],
            )

        # Build BM25 sparse index
        tokenized = [t.lower().split() for t in child_docs]
        self._bm25[doc_id] = {
            "bm25": BM25Okapi(tokenized),
            "child_texts": child_docs,
            "child_ids": child_ids,
        }

        return len(child_ids)

    def document_indexed(self, doc_id: str) -> bool:
        try:
            self.chroma.get_collection(f"doc_{doc_id}")
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    #  Retrieval helpers                                                   #
    # ------------------------------------------------------------------ #

    def _dense_search(
        self, doc_id: str, query_text: str, top_k: int = 20
    ) -> List[Tuple[str, float]]:
        """Dense cosine-similarity vector search."""
        collection = self.chroma.get_collection(f"doc_{doc_id}")
        n = min(top_k, collection.count())
        if n == 0:
            return []
        emb = self.embedder.encode([query_text], show_progress_bar=False)[0].tolist()
        res = collection.query(
            query_embeddings=[emb],
            n_results=n,
            include=["distances"],
        )
        ids = res["ids"][0]
        dists = res["distances"][0]
        # cosine distance → similarity (lower dist = higher sim)
        sims = [1.0 - d for d in dists]
        return list(zip(ids, sims))

    def _bm25_search(
        self, doc_id: str, query: str, top_k: int = 20
    ) -> List[Tuple[str, float]]:
        """Sparse BM25 keyword search."""
        idx = self._bm25.get(doc_id)
        if idx is None:
            return []
        scores = idx["bm25"].get_scores(query.lower().split())
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            (idx["child_ids"][i], float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]

    @staticmethod
    def _rrf_fusion(
        *result_lists: List[Tuple[str, float]], k: int = 60
    ) -> List[Tuple[str, float]]:
        """Reciprocal Rank Fusion across multiple result lists (Improvement #2)."""
        scores: Dict[str, float] = {}
        for results in result_lists:
            for rank, (doc_id, _) in enumerate(results):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def _hyde_generate(self, question: str) -> str:
        """
        HyDE (Improvement #3): generate a hypothetical answer paragraph,
        then embed THAT for retrieval instead of the raw question.
        Closes the vocabulary gap between short user queries and long contract clauses.
        """
        resp = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=180,
            system=(
                "You are a gas storage contract expert. "
                "Write a realistic 2–3 sentence contract clause that would answer the question. "
                "Use technical language: kWh/h, WGV, injection rate, REGENT, etc. "
                "Do NOT answer the question — write as if it were contract text."
            ),
            messages=[{"role": "user", "content": question}],
        )
        return resp.content[0].text

    def _fetch_parents(
        self, doc_id: str, child_ids: List[str]
    ) -> List[Dict]:
        """
        Parent-child lookup (Improvement #1):
        child IDs were retrieved for precision; now fetch their full parent texts
        to give the LLM maximum context.
        """
        if not child_ids:
            return []
        collection = self.chroma.get_collection(f"doc_{doc_id}")
        res = collection.get(ids=child_ids, include=["metadatas", "documents"])
        seen_parents: Dict[str, Dict] = {}
        for cid, meta, doc in zip(res["ids"], res["metadatas"], res["documents"]):
            pid = meta.get("parent_id", cid)
            if pid not in seen_parents:
                seen_parents[pid] = {
                    "id": pid,
                    "child_id": cid,
                    "text": meta.get("parent_text") or doc,
                    "article": meta.get("article", ""),
                    "clause_type": meta.get("clause_type", ""),
                }
        return list(seen_parents.values())

    def _rerank(
        self, question: str, candidates: List[Dict], top_k: int = 5
    ) -> List[Dict]:
        """
        Cross-encoder re-ranking (Improvement #4):
        bi-encoder retrieval maximises recall; cross-encoder here maximises precision
        by jointly encoding query+passage.
        """
        if not candidates:
            return []
        pairs = [(question, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores.tolist()), key=lambda x: x[1], reverse=True)
        return [c for c, _ in ranked[:top_k]]

    # ------------------------------------------------------------------ #
    #  Main query pipeline                                                 #
    # ------------------------------------------------------------------ #

    def query(
        self,
        doc_id: str,
        question: str,
        history: Optional[List[Dict]] = None,
    ) -> Tuple[str, List[Dict]]:
        """
        Full 5-improvement pipeline:
          Step 1  HyDE            — generate hypothetical answer for embedding
          Step 2  Hybrid search   — dense (hypothesis) + dense (question) + BM25 (question)
          Step 3  RRF fusion      — merge all result lists
          Step 4  Parent fetch    — swap child snippets for full article contexts
          Step 5  Cross-encoder   — re-rank parent contexts by joint query+passage score
          Step 6  Generation      — call Claude Sonnet with ranked context
        """
        history = history or []

        # Step 1: HyDE
        hypothesis = self._hyde_generate(question)

        # Step 2 + 3: Hybrid search → RRF
        dense_hyp = self._dense_search(doc_id, hypothesis, top_k=20)
        dense_q = self._dense_search(doc_id, question, top_k=15)
        sparse_q = self._bm25_search(doc_id, question, top_k=20)

        fused = self._rrf_fusion(dense_hyp, dense_q, sparse_q)[:25]
        top_child_ids = [cid for cid, _ in fused]

        # Step 4: Fetch parent texts
        parents = self._fetch_parents(doc_id, top_child_ids)

        # Step 5: Cross-encoder re-rank
        ranked = self._rerank(question, parents, top_k=5)

        # Step 6: Build structured context and generate answer
        context_blocks = "\n\n".join(
            f"[Source {i + 1} | {c['article']} | type:{c['clause_type']}]\n{c['text']}"
            for i, c in enumerate(ranked)
        )

        msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in history[-8:]
        ]
        msgs.append(
            {
                "role": "user",
                "content": (
                    f"RETRIEVED CONTRACT CONTEXT (re-ranked, most relevant first):\n\n"
                    f"{context_blocks}\n\n"
                    f"---\n\n"
                    f"Question: {question}"
                ),
            }
        )

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=msgs,
        )

        answer = response.content[0].text
        sources = [
            {"article": c["article"], "clause_type": c["clause_type"], "excerpt": c["text"][:300]}
            for c in ranked[:3]
        ]
        return answer, sources

    # ------------------------------------------------------------------ #
    #  Structured parameter extraction                                     #
    # ------------------------------------------------------------------ #

    def extract_structured_params(self, doc_id: str, full_text: str) -> Dict:
        """
        Improvement #5 — structured metadata extraction:
        Run a dedicated extraction pass over the full contract text.
        Returns typed JSON ready for direct ingestion into valuation models.
        """
        # Use first 12,000 chars to stay within context limits
        excerpt = full_text[:12000]

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system="You are a gas storage contract parameter extractor. Return ONLY valid JSON, no markdown, no explanation.",
            messages=[
                {
                    "role": "user",
                    "content": f"""Extract ALL quantitative parameters from this gas storage contract.

CONTRACT TEXT:
{excerpt}

Return this exact JSON schema (fill every field you can find, null for missing):
{{
  "contract_overview": {{
    "product_name": null,
    "operator": null,
    "storage_location": null,
    "term_start": null,
    "term_end": null,
    "allocation_mechanism": null,
    "regulatory_framework": null
  }},
  "capacity": {{
    "working_gas_volume_kwh": null,
    "working_gas_volume_twh": null,
    "firm_injection_rate_kwh_h": null,
    "interruptible_injection_rate_kwh_h": null,
    "firm_withdrawal_rate_kwh_h": null,
    "interruptible_withdrawal_rate_kwh_h": null,
    "sap_at_max_entry_capacity_kwh_h": null
  }},
  "rate_curves": {{
    "injection_curve": {{
      "trigger_wgv_pct": null,
      "formula": null,
      "note": null
    }},
    "withdrawal_curve": {{
      "trigger_wgv_pct": null,
      "formula": null,
      "note": null
    }}
  }},
  "fees": {{
    "storage_fee_basis": null,
    "excess_injection_tariff_ct_per_kwh_h_per_day": null,
    "excess_withdrawal_tariff_ct_per_kwh_h_per_day": null,
    "sap_at_booking_fee_eur_per_kwh_h": null,
    "sap_at_grid_fees_eur_per_kwh_h": null
  }},
  "operations": {{
    "renomination_processing_hours": null,
    "allocation_procedure": null,
    "balancing_group_notice_days": null,
    "sap_at_booking_lead_days": null
  }},
  "delivery_points": [],
  "risk_flags": []
}}""",
                }
            ],
        )

        raw = response.content[0].text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"parse_error": True, "raw_response": raw}
