"""
document_processor.py
PDF ingestion with structural detection and parent-child chunking.
Improvement #1: Parent-child chunking
Improvement #5: Structured metadata extraction
"""

import re
import io
import hashlib
from typing import List, Dict

import pdfplumber


class DocumentProcessor:

    def __init__(self):
        self.documents: Dict[str, Dict] = {}

    def process_pdf(self, content: bytes, filename: str) -> str:
        doc_id = hashlib.md5(content).hexdigest()[:12]
        text = self._extract_text(content)
        parents = self._detect_structure(text)
        chunks = self._create_parent_child_chunks(parents)
        self.documents[doc_id] = {
            "filename": filename,
            "chunks": chunks,
            "full_text": text,
        }
        return doc_id

    def get_chunks(self, doc_id: str) -> List[Dict]:
        return self.documents.get(doc_id, {}).get("chunks", [])

    def get_full_text(self, doc_id: str) -> str:
        return self.documents.get(doc_id, {}).get("full_text", "")

    def get_filename(self, doc_id: str) -> str:
        return self.documents.get(doc_id, {}).get("filename", "")

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _extract_text(self, content: bytes) -> str:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages]
        return "\n\n".join(p for p in pages if p.strip())

    def _detect_structure(self, text: str) -> List[Dict]:
        """
        Detect Articles / Annexes / §§ / Sections as parent boundaries.
        Each parent becomes one retrieval unit; its children are used for
        precise embedding while the full parent text is returned to the LLM.
        """
        pattern = re.compile(
            r"(?:^|\n)"
            r"((?:Article\s+\d+|Annex\s+\d+(?:\.\d+)?|§\s*\d+|Section\s+\d+)"
            r"[^\n]{0,80})",
            re.MULTILINE | re.IGNORECASE,
        )
        splits = list(pattern.finditer(text))

        parents = []
        for i, match in enumerate(splits):
            start = match.start()
            end = splits[i + 1].start() if i + 1 < len(splits) else len(text)
            section_text = text[start:end].strip()
            if len(section_text) < 60:
                continue
            heading = match.group(1).strip()
            parents.append(
                {
                    "heading": heading,
                    "text": section_text,
                    "clause_type": self._classify_clause(heading, section_text),
                    "parent_id": f"p{i:03d}",
                }
            )

        # Fallback: no structural markers found → paragraph-level parents
        if not parents:
            paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 80]
            for i, para in enumerate(paras):
                parents.append(
                    {
                        "heading": f"Paragraph {i + 1}",
                        "text": para,
                        "clause_type": "general",
                        "parent_id": f"p{i:03d}",
                    }
                )
        return parents

    def _classify_clause(self, heading: str, text: str) -> str:
        """Metadata tag for metadata-filtered retrieval (Improvement #5)."""
        h = heading.lower()
        t = text.lower()
        if any(w in h for w in ["fee", "price", "tariff", "payment", "invoice"]):
            return "fee"
        if any(w in h for w in ["capacity", "injection", "withdrawal", "storage service"]):
            return "capacity"
        if any(w in h for w in ["curve"]):
            return "capacity"
        if any(w in h for w in ["operation", "nominat"]):
            return "operational"
        if any(w in h for w in ["delivery", "point"]):
            return "delivery"
        if any(w in h for w in ["quality", "gas spec"]):
            return "quality"
        if any(w in h for w in ["regent", "regulation", "cross-border"]):
            return "regulatory"
        if "annex 2" in h or "sap at" in t or "cegh" in t:
            return "austrian_access"
        # Content-level fallback
        if any(w in t for w in ["kwh/h", "injection rate", "withdrawal rate", "wgv"]):
            return "capacity"
        if any(w in t for w in ["ct/(kwh", "tariff", "fee"]):
            return "fee"
        return "general"

    def _create_parent_child_chunks(self, parents: List[Dict]) -> List[Dict]:
        """
        Parent-child chunking (Improvement #1):
          child  → small, embedded for precise retrieval
          parent → full article text, returned to LLM for answer generation
        """
        chunks = []
        for parent in parents:
            children = self._split_children(parent["text"])
            chunks.append(
                {
                    "parent_id": parent["parent_id"],
                    "parent_text": parent["text"],
                    "article": parent["heading"],
                    "clause_type": parent["clause_type"],
                    "children": children,
                }
            )
        return chunks

    def _split_children(self, text: str, max_words: int = 120) -> List[Dict]:
        """Split parent into sentence-level children for precise embedding."""
        # Split on sentence boundaries
        raw = re.split(r"(?<=[.!?])\s+(?=[A-Z\(])", text)
        children, buf, buf_len = [], [], 0
        for sent in raw:
            sent = sent.strip()
            if not sent:
                continue
            wc = len(sent.split())
            if buf_len + wc > max_words and buf:
                children.append({"text": " ".join(buf)})
                buf, buf_len = [sent], wc
            else:
                buf.append(sent)
                buf_len += wc
        if buf:
            children.append({"text": " ".join(buf)})
        return children or [{"text": text}]
