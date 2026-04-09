"""
main.py  —  FastAPI application
Serves the RAG API at /api/* and the React frontend at /.
"""

import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from document_processor import DocumentProcessor
from rag_engine import RAGEngine

app = FastAPI(title="Gas Storage Contract Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loaded singletons (models load on first request, not import)
_processor: Optional[DocumentProcessor] = None
_rag: Optional[RAGEngine] = None


def get_processor() -> DocumentProcessor:
    global _processor
    if _processor is None:
        _processor = DocumentProcessor()
    return _processor


def get_rag() -> RAGEngine:
    global _rag
    if _rag is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not set")
        _rag = RAGEngine()
    return _rag


# ------------------------------------------------------------------ #
#  Pydantic schemas                                                    #
# ------------------------------------------------------------------ #

class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    doc_id: str
    question: str
    history: List[ChatMessage] = []


class SummaryRequest(BaseModel):
    doc_id: str


# ------------------------------------------------------------------ #
#  API routes                                                          #
# ------------------------------------------------------------------ #

@app.get("/api/health")
def health():
    return {"status": "ok", "anthropic_key_set": bool(os.environ.get("ANTHROPIC_API_KEY"))}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a PDF contract."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    content = await file.read()
    if len(content) > 50 * 1024 * 1024:  # 50 MB limit
        raise HTTPException(status_code=400, detail="File too large (max 50 MB)")

    proc = get_processor()
    rag = get_rag()

    doc_id = proc.process_pdf(content, file.filename)
    chunks = proc.get_chunks(doc_id)

    if not chunks:
        raise HTTPException(status_code=422, detail="Could not extract text from PDF")

    num_chunks = rag.index_document(doc_id, chunks)

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks_indexed": num_chunks,
        "status": "ready",
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Query the indexed contract using the full 5-improvement RAG pipeline."""
    rag = get_rag()

    if not rag.document_indexed(req.doc_id):
        raise HTTPException(status_code=404, detail="Document not found. Please re-upload.")

    history = [{"role": m.role, "content": m.content} for m in req.history]
    answer, sources = rag.query(req.doc_id, req.question, history)

    return {"answer": answer, "sources": sources}


@app.get("/api/session-facts/{doc_id}")
async def session_facts(doc_id: str):
    """Return all contract facts confirmed during this session — quant model export."""
    rag = get_rag()
    if not rag.document_indexed(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    facts = rag.get_session_facts(doc_id)
    return {"doc_id": doc_id, "confirmed_facts": facts, "count": len(facts)}


@app.post("/api/summary")
async def summary(req: SummaryRequest):
    """Extract all structured quantitative parameters from the contract."""
    proc = get_processor()
    rag = get_rag()

    if not rag.document_indexed(req.doc_id):
        raise HTTPException(status_code=404, detail="Document not found. Please re-upload.")

    full_text = proc.get_full_text(req.doc_id)
    params = rag.extract_structured_params(req.doc_id, full_text)

    return {"params": params, "filename": proc.get_filename(req.doc_id)}


# ------------------------------------------------------------------ #
#  Serve React SPA                                                     #
# ------------------------------------------------------------------ #

FRONTEND_DIR = Path("/app/frontend")

if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str = ""):
        index = FRONTEND_DIR / "index.html"
        if index.exists():
            return FileResponse(index)
        return {"error": "Frontend not found"}
