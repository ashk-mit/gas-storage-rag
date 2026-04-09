"""
rag_engine.py
Production RAG pipeline — 10-improvement stack for European gas storage contracts.

Batch 1 (original 5):
  1. Parent-child chunking          -> document_processor.py
  2. Hybrid search BM25 + dense     -> _dense_search + _bm25_search + _rrf_fusion
  3. HyDE query expansion           -> _hyde_generate
  4. Cross-encoder re-ranking       -> _rerank
  5. Structured metadata indexing   -> metadata fields + extract_structured_params

Batch 2 (new 5):
  6. Multi-query expansion          -> _multi_query  (3 paraphrases per question)
  7. Lost-in-middle fix             -> _lost_in_middle_order  (positional reordering)
  8. Entity memory / facts cache    -> ContractFactsCache  (session-level param dict)
  9. Contextual compression         -> _compress_chunk  (strip boilerplate per chunk)
 10. REGENT version-aware retrieval -> _version_boost  (prefer REGENT 2026 chunks)
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
import anthropic


EMBED_MODEL       = os.environ.get("EMBED_MODEL",   "BAAI/bge-small-en-v1.5")
RERANK_MODEL      = os.environ.get("RERANK_MODEL",  "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHROMA_PATH       = os.environ.get("CHROMA_PATH",   "/data/chroma")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

REGULATORY_TERMS = {
    "regent", "discount", "tariff", "account", "balancing", "undiscounted",
    "bk9", "network", "transmission", "capacity discount", "cross-border",
}

SYSTEM_PROMPT = """You are a European natural gas storage contract analyst.
Your outputs feed directly into quantitative asset valuation models and Monte Carlo simulations.

Rules:
- Quote exact values with full units (e.g. 8,438 kWh/h, 3.9 ct/(kWh/h)/d)
- Write formulas in mathematical notation: IR[%] = WGV[%] x (-2) + 240
- Flag conditional/interruptible rates with WARNING
- End every numerical answer with a QUANT PARAMS block:
  ```json
  { "param": value }
  ```
- Cite which source chunks you used (e.g. [Source 2])
- Never invent values; if uncertain say not found in retrieved context
- If confirmed facts are provided in the session context, prefer them over retrieved text
"""


class ContractFactsCache:
    """
    Improvement 8: Session-level entity memory.
    Accumulates confirmed contract parameters across conversation turns.
    Injected into every LLM call so confirmed values are never re-retrieved.
    """

    def __init__(self):
        self.facts: Dict[str, object] = {}

    def update_from_answer(self, answer: str, client: anthropic.Anthropic) -> None:
        try:
            resp = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=300,
                system=(
                    "Extract confirmed numerical facts from this gas storage contract answer. "
                    "Return ONLY a flat JSON object {param_name: value}. "
                    "Use snake_case keys. Include units in the value string. "
                    "Return empty {} if no clear facts were confirmed. "
                    "No markdown, no explanation."
                ),
                messages=[{"role": "user", "content": f"Answer:\n{answer}"}],
            )
            raw = resp.content[0].text.strip()
            new_facts = json.loads(raw)
            if isinstance(new_facts, dict):
                self.facts.update(new_facts)
        except Exception:
            pass

    def to_context_block(self) -> str:
        if not self.facts:
            return ""
        return (
            "CONFIRMED CONTRACT FACTS (from this session - "
            "prefer these over retrieved text when they match the question):\n"
            + json.dumps(self.facts, indent=2)
        )

    def dump(self) -> Dict:
        return dict(self.facts)


class RAGEngine:

    def __init__(self):
        print("[RAG] Loading embedding model...")
        self.embedder = SentenceTransformer(EMBED_MODEL)

        print("[RAG] Loading cross-encoder re-ranker...")
        self.reranker = CrossEncoder(RERANK_MODEL)

        print("[RAG] Connecting to ChromaDB...")
        self.chroma = chromadb.PersistentClient(path=CHROMA_PATH)

        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        self._bm25: Dict[str, Dict] = {}
        self._caches: Dict[str, ContractFactsCache] = {}

        print("[RAG] Ready - 10-improvement pipeline active.")

    def _get_cache(self, doc_id: str) -> ContractFactsCache:
        if doc_id not in self._caches:
            self._caches[doc_id] = ContractFactsCache()
        return self._caches[doc_id]

    # ------------------------------------------------------------------ #
    #  Indexing                                                            #
    # ------------------------------------------------------------------ #

    def index_document(self, doc_id: str, chunks: List[Dict]) -> int:
        collection = self.chroma.get_or_create_collection(
            name=f"doc_{doc_id}",
            metadata={"hnsw:space": "cosine"},
        )

        child_ids, child_docs, child_embeds, child_metas = [], [], [], []

        for chunk in chunks:
            reg_version = self._detect_regulatory_version(chunk["parent_text"])
            for i, child in enumerate(chunk["children"]):
                cid  = f"{chunk['parent_id']}_c{i:03d}"
                text = child["text"]
                child_ids.append(cid)
                child_docs.append(text)
                child_metas.append({
                    "parent_id":          chunk["parent_id"],
                    "parent_text":        chunk["parent_text"][:3000],
                    "article":            chunk["article"][:200],
                    "clause_type":        chunk["clause_type"],
                    "regulatory_version": reg_version,
                })

        if not child_ids:
            return 0

        child_embeds = self.embedder.encode(child_docs, show_progress_bar=False).tolist()

        for start in range(0, len(child_ids), 500):
            sl = slice(start, start + 500)
            collection.upsert(
                ids=child_ids[sl],
                embeddings=child_embeds[sl],
                documents=child_docs[sl],
                metadatas=child_metas[sl],
            )

        tokenized = [t.lower().split() for t in child_docs]
        self._bm25[doc_id] = {
            "bm25":        BM25Okapi(tokenized),
            "child_texts": child_docs,
            "child_ids":   child_ids,
        }
        return len(child_ids)

    def document_indexed(self, doc_id: str) -> bool:
        try:
            self.chroma.get_collection(f"doc_{doc_id}")
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    #  Improvement 10: REGENT version detection + boost                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _detect_regulatory_version(text: str) -> str:
        if "BK9-23/610" in text or "REGENT 2026" in text:
            return "REGENT_2026"
        if "BK9-19/610" in text or "REGENT 2021" in text:
            return "REGENT_2021"
        return "unversioned"

    @staticmethod
    def _version_boost(
        results: List[Tuple[str, float]],
        query: str,
        metadata_map: Dict[str, Dict],
    ) -> List[Tuple[str, float]]:
        q_lower = query.lower()
        is_reg_query = any(term in q_lower for term in REGULATORY_TERMS)
        if not is_reg_query:
            return results
        boosted = []
        for cid, score in results:
            version = metadata_map.get(cid, {}).get("regulatory_version", "")
            multiplier = 1.3 if version == "REGENT_2026" else 1.0
            boosted.append((cid, score * multiplier))
        return sorted(boosted, key=lambda x: x[1], reverse=True)

    # ------------------------------------------------------------------ #
    #  Retrieval helpers                                                   #
    # ------------------------------------------------------------------ #

    def _dense_search(
        self, doc_id: str, query_text: str, top_k: int = 20
    ) -> List[Tuple[str, float]]:
        collection = self.chroma.get_collection(f"doc_{doc_id}")
        n = min(top_k, collection.count())
        if n == 0:
            return []
        emb = self.embedder.encode([query_text], show_progress_bar=False)[0].tolist()
        res = collection.query(
            query_embeddings=[emb], n_results=n, include=["distances"]
        )
        return [
            (cid, 1.0 - dist)
            for cid, dist in zip(res["ids"][0], res["distances"][0])
        ]

    def _bm25_search(
        self, doc_id: str, query: str, top_k: int = 20
    ) -> List[Tuple[str, float]]:
        idx = self._bm25.get(doc_id)
        if idx is None:
            return []
        scores = idx["bm25"].get_scores(query.lower().split())
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            (idx["child_ids"][i], float(scores[i]))
            for i in ranked if scores[i] > 0
        ]

    @staticmethod
    def _rrf_fusion(
        *result_lists: List[Tuple[str, float]], k: int = 60
    ) -> List[Tuple[str, float]]:
        scores: Dict[str, float] = {}
        for results in result_lists:
            for rank, (doc_id, _) in enumerate(results):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # ------------------------------------------------------------------ #
    #  Improvement 3: HyDE                                                #
    # ------------------------------------------------------------------ #

    def _hyde_generate(self, question: str) -> str:
        resp = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=180,
            system=(
                "You are a gas storage contract expert. "
                "Write a realistic 2-3 sentence contract clause that would answer "
                "the question. Use technical language: kWh/h, WGV, injection rate, "
                "REGENT, etc. Do NOT answer the question - write as contract text."
            ),
            messages=[{"role": "user", "content": question}],
        )
        return resp.content[0].text

    # ------------------------------------------------------------------ #
    #  Improvement 6: Multi-query expansion                               #
    # ------------------------------------------------------------------ #

    def _multi_query(self, question: str) -> List[str]:
        try:
            resp = self.client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=200,
                system=(
                    "You are a gas storage contract search expert. "
                    "Return ONLY a valid JSON array of exactly 3 strings - "
                    "alternative phrasings using different technical vocabulary "
                    "(e.g. fill level vs WGV, ratchet vs curve, "
                    "SAP AT vs Austrian connection). "
                    "No markdown, no explanation, just the JSON array."
                ),
                messages=[{"role": "user", "content": f"Rephrase:\n{question}"}],
            )
            paraphrases = json.loads(resp.content[0].text.strip())
            if isinstance(paraphrases, list):
                return [str(p) for p in paraphrases[:3]]
        except Exception:
            pass
        return [question]

    # ------------------------------------------------------------------ #
    #  Parent fetch                                                        #
    # ------------------------------------------------------------------ #

    def _fetch_parents(
        self, doc_id: str, child_ids: List[str]
    ) -> Tuple[List[Dict], Dict[str, Dict]]:
        if not child_ids:
            return [], {}
        collection = self.chroma.get_collection(f"doc_{doc_id}")
        res = collection.get(ids=child_ids, include=["metadatas", "documents"])

        seen_parents: Dict[str, Dict] = {}
        metadata_map: Dict[str, Dict] = {}

        for cid, meta, doc in zip(res["ids"], res["metadatas"], res["documents"]):
            metadata_map[cid] = meta
            pid = meta.get("parent_id", cid)
            if pid not in seen_parents:
                seen_parents[pid] = {
                    "id":                 pid,
                    "child_id":           cid,
                    "text":               meta.get("parent_text") or doc,
                    "article":            meta.get("article", ""),
                    "clause_type":        meta.get("clause_type", ""),
                    "regulatory_version": meta.get("regulatory_version", ""),
                }
        return list(seen_parents.values()), metadata_map

    # ------------------------------------------------------------------ #
    #  Improvement 4: Cross-encoder re-ranking                            #
    # ------------------------------------------------------------------ #

    def _rerank(
        self, question: str, candidates: List[Dict], top_k: int = 6
    ) -> List[Dict]:
        if not candidates:
            return []
        pairs  = [(question, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(candidates, scores.tolist()), key=lambda x: x[1], reverse=True
        )
        return [c for c, _ in ranked[:top_k]]

    # ------------------------------------------------------------------ #
    #  Improvement 7: Lost-in-middle reordering                           #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _lost_in_middle_order(chunks: List[Dict]) -> List[Dict]:
        if len(chunks) <= 2:
            return chunks
        positions = [0, len(chunks) - 1, 1, len(chunks) - 2, 2]
        result = [None] * len(chunks)
        for i, chunk in enumerate(chunks):
            if i < len(positions):
                result[positions[i]] = chunk
        filled = [c for c in result if c is not None]
        extras = [c for c in chunks if c not in filled]
        return filled + extras

    # ------------------------------------------------------------------ #
    #  Improvement 9: Contextual compression                              #
    # ------------------------------------------------------------------ #

    def _compress_chunk(self, query: str, chunk_text: str) -> str:
        try:
            resp = self.client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=350,
                system=(
                    "You are a gas storage contract analyst. "
                    "Extract ONLY the sentences from the clause that directly "
                    "answer or inform the question. "
                    "Preserve exact numbers, units, and formulas verbatim. "
                    "Return the extracted sentences only - no preamble."
                ),
                messages=[{
                    "role": "user",
                    "content": f"Question: {query}\n\nClause:\n{chunk_text}",
                }],
            )
            compressed = resp.content[0].text.strip()
            return compressed if len(compressed) >= 60 else chunk_text
        except Exception:
            return chunk_text

    # ------------------------------------------------------------------ #
    #  Main query pipeline                                                 #
    # ------------------------------------------------------------------ #

    def query(
        self,
        doc_id:   str,
        question: str,
        history:  Optional[List[Dict]] = None,
    ) -> Tuple[str, List[Dict]]:
        """
        10-improvement pipeline:
          1  HyDE              -> hypothetical clause embedding
          2  Multi-query       -> 3 paraphrases for vocabulary coverage
          3  Hybrid search     -> dense (HyDE) + dense (paraphrases) + BM25
          4  RRF fusion        -> merge all result lists
          5  Version boost     -> prefer REGENT 2026 on regulatory queries
          6  Parent fetch      -> swap child snippets for full Article texts
          7  Cross-encoder     -> re-rank top-25, keep top-6
          8  Compression       -> strip boilerplate from each chunk
          9  Lost-in-middle    -> reorder so best chunks are at edges
          10 Entity memory     -> inject confirmed session facts
          11 Generation        -> Claude Sonnet with full structured context
          12 Cache update      -> extract new facts from answer
        """
        history = history or []
        cache   = self._get_cache(doc_id)

        # 1. HyDE
        hypothesis = self._hyde_generate(question)

        # 2. Multi-query paraphrases
        paraphrases = self._multi_query(question)

        # 3. All searches
        dense_hyp  = self._dense_search(doc_id, hypothesis, top_k=20)
        dense_orig = self._dense_search(doc_id, question,   top_k=15)
        sparse_q   = self._bm25_search(doc_id,  question,   top_k=20)
        para_results = [
            self._dense_search(doc_id, p, top_k=10) for p in paraphrases
        ]

        # 4. RRF fusion
        fused = self._rrf_fusion(
            dense_hyp, dense_orig, sparse_q, *para_results
        )[:30]
        top_child_ids = [cid for cid, _ in fused]

        # 5-6. Fetch parents + version boost
        parents, metadata_map = self._fetch_parents(doc_id, top_child_ids)
        fused_boosted = self._version_boost(fused, question, metadata_map)
        id_order = {cid: rank for rank, (cid, _) in enumerate(fused_boosted)}
        parents_sorted = sorted(
            parents, key=lambda p: id_order.get(p["child_id"], 999)
        )

        # 7. Cross-encoder re-ranking
        ranked = self._rerank(question, parents_sorted[:25], top_k=6)

        # 8. Contextual compression
        compressed = [
            {**chunk, "text": self._compress_chunk(question, chunk["text"])}
            for chunk in ranked
        ]

        # 9. Lost-in-middle reordering
        final_chunks = self._lost_in_middle_order(compressed[:5])

        # 10. Build context with entity memory
        context_blocks = "\n\n".join(
            f"[Source {i+1} | {c['article']} | "
            f"type:{c['clause_type']} | reg:{c['regulatory_version']}]\n{c['text']}"
            for i, c in enumerate(final_chunks)
        )

        facts_block = cache.to_context_block()
        user_content = (
            (f"{facts_block}\n\n") if facts_block else ""
        ) + (
            f"RETRIEVED CONTRACT CONTEXT "
            f"(re-ranked + compressed, best chunks at start/end):\n\n"
            f"{context_blocks}\n\n---\n\nQuestion: {question}"
        )

        # 11. Generate answer
        msgs = [{"role": m["role"], "content": m["content"]} for m in history[-8:]]
        msgs.append({"role": "user", "content": user_content})

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=msgs,
        )
        answer = response.content[0].text

        # 12. Update entity memory cache
        cache.update_from_answer(answer, self.client)

        sources = [
            {
                "article":            c["article"],
                "clause_type":        c["clause_type"],
                "regulatory_version": c["regulatory_version"],
                "excerpt":            c["text"][:300],
            }
            for c in final_chunks[:3]
        ]
        return answer, sources

    # ------------------------------------------------------------------ #
    #  Session facts export                                                #
    # ------------------------------------------------------------------ #

    def get_session_facts(self, doc_id: str) -> Dict:
        """Return all confirmed facts from this session for quant model export."""
        return self._get_cache(doc_id).dump()

    # ------------------------------------------------------------------ #
    #  Structured parameter extraction (Improvement 5)                    #
    # ------------------------------------------------------------------ #

    def extract_structured_params(self, doc_id: str, full_text: str) -> Dict:
        excerpt = full_text[:12000]

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system="You are a gas storage contract parameter extractor. Return ONLY valid JSON, no markdown, no explanation.",
            messages=[{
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
            }],
        )

        raw = (
            response.content[0].text
            .strip()
            .lstrip("```json")
            .lstrip("```")
            .rstrip("```")
            .strip()
        )
        try:
            params = json.loads(raw)
            if doc_id and isinstance(params.get("capacity"), dict):
                cache = self._get_cache(doc_id)
                flat = {k: v for k, v in params["capacity"].items() if v is not None}
                cache.facts.update(flat)
            return params
        except json.JSONDecodeError:
            return {"parse_error": True, "raw_response": raw}
