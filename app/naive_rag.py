"""Single-shot Naive RAG baseline (no version filtering, no grading/rewrite, no deterministic repair/HITL)."""
from __future__ import annotations

import time
from typing import Any

from app.guards import DISCLAIMER_TH, normalize_citations
from app.llm import LLMBackend
from app.retriever import ThaiHybridRetriever


class NaiveRAGEngine:
    """Baseline single-shot RAG for paired comparison against CRAG."""

    def __init__(self, llm: LLMBackend, retriever: ThaiHybridRetriever | None = None) -> None:
        self.llm = llm
        self.retriever = retriever or ThaiHybridRetriever()

    def ask(self, query: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = self.retriever.naive_retrieve(query, k=4)
        repaired = False
        parse_ok = True
        try:
            raw = self.llm.naive_answer(query, chunks)
            repaired = bool(raw.get("_repaired", False))
            if raw.get("citations"):
                raw["citations"] = normalize_citations(raw["citations"], chunks)
        except Exception as exc:
            parse_ok = False
            raw = {
                "answer_th": f"ไม่สามารถประมวลผลคำตอบจากโมเดลได้: {exc}",
                "abstained": True,
                "abstain_reason": "structured_parse_error",
                "citations": [],
                "requires_human_review": False,
                "review_reason": "",
            }

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "mode": "naive",
            "query": query,
            "answer_th": f"{raw['answer_th']}\n\n{DISCLAIMER_TH}",
            "raw_answer_th": raw["answer_th"],
            "abstained": bool(raw.get("abstained", False)),
            "abstain_reason": raw.get("abstain_reason", ""),
            "citations": raw.get("citations", []),
            "retrieved_chunks": chunks,
            "relevant_chunks": chunks,
            "requires_human_review": bool(raw.get("requires_human_review", False)),
            "review_reason": raw.get("review_reason", ""),
            "injection_blocked": False,
            "pii_redactions": [],
            "parse_ok": parse_ok,
            "repaired_json": repaired,
            "latency_ms": latency_ms,
        }
