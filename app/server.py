"""FastAPI server for Thai Policy CRAG (Chat, Live Graph Trace, and Persistent HITL Review Console)."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.corpus import list_corpus_catalog
from app.crag_graph import CRAGEngine
from app.llm import DEFAULT_MODEL, MockLLMBackend, OllamaLLMBackend
from app.review_store import ReviewConflictError, ReviewNotFoundError

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    query: str
    thread_id: str | None = None
    enable_hitl: bool = True


class DecisionRequest(BaseModel):
    decision: Literal["approved", "edited", "rejected"]
    reviewer_note: str = ""
    edited_answer: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    llm_mode = os.getenv("CRAG_LLM_MODE", "ollama").lower()
    model_name = os.getenv("CRAG_MODEL", DEFAULT_MODEL)
    db_dir = os.getenv("CRAG_DB_DIR")

    llm = MockLLMBackend(model_name="mock") if llm_mode == "mock" else OllamaLLMBackend(model_name=model_name)
    engine = CRAGEngine(llm=llm, db_dir=db_dir)
    app.state.engine = engine
    app.state.llm_mode = llm_mode
    try:
        yield
    finally:
        engine.close()


app = FastAPI(title="Thai Policy & Labor Law CRAG", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    engine: CRAGEngine = app.state.engine
    return {
        "status": "ok",
        "llm_mode": app.state.llm_mode,
        "model": engine.llm.model_name,
        "corpus_docs": len(list_corpus_catalog()),
    }


@app.get("/api/corpus")
def get_corpus() -> dict[str, Any]:
    return {"documents": list_corpus_catalog()}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    engine: CRAGEngine = app.state.engine
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="คำถามต้องไม่ว่างเปล่า")
    return engine.ask(req.query.strip(), thread_id=req.thread_id, enable_hitl=req.enable_hitl)


@app.get("/api/threads/{thread_id}")
def get_thread(thread_id: str) -> dict[str, Any]:
    engine: CRAGEngine = app.state.engine
    res = engine.get_thread_state(thread_id)
    if res.get("status") == "not_found":
        raise HTTPException(status_code=404, detail=f"ไม่พบ thread {thread_id}")
    return res


@app.get("/api/reviews")
def list_reviews(status: str | None = None) -> dict[str, Any]:
    engine: CRAGEngine = app.state.engine
    return {"reviews": engine.review_store.list_reviews(status=status)}


@app.post("/api/reviews/{review_id}/decision")
def decide_review(review_id: str, req: DecisionRequest) -> dict[str, Any]:
    engine: CRAGEngine = app.state.engine
    try:
        return engine.resume_review(
            review_id=review_id,
            decision=req.decision,
            reviewer_note=req.reviewer_note,
            edited_answer=req.edited_answer,
        )
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ReviewConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
