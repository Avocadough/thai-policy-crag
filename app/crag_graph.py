"""LangGraph Cyclic Corrective & Agentic RAG (CRAG) Engine with SqliteSaver HITL."""
from __future__ import annotations

import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.guards import (
    DISCLAIMER_TH,
    check_prompt_injection,
    detect_high_risk,
    detect_version_comparison_intent,
    mask_pii,
    normalize_citations,
    verify_grounding as run_deterministic_verify,
)
from app.llm import LLMBackend
from app.retriever import ThaiHybridRetriever
from app.review_store import ReviewStore
from app.schemas import PolicyAnswer


class CRAGState(TypedDict, total=False):
    thread_id: str
    review_id: str
    enable_hitl: bool
    raw_query: str
    masked_query: str
    pii_redactions: list[dict[str, str]]
    injection_blocked: bool
    injection_reason: str

    intent: str
    include_superseded: bool
    high_risk: bool
    risk_reason: str
    sub_queries: list[str]
    prior_queries: list[str]

    retrieved_chunks: list[dict[str, Any]]
    relevant_chunks: list[dict[str, Any]]
    rewrite_count: int
    repair_count: int

    draft_answer: dict[str, Any]
    grounding_report: dict[str, Any]
    requires_human_review: bool
    review_reason: str
    review_decision: str
    reviewer_note: str

    final_answer: str
    abstained: bool
    abstain_reason: str
    citations: list[dict[str, Any]]
    status: str  # completed | waiting_review | blocked | abstained | rejected
    parse_ok: bool
    repaired_json: bool
    trace: list[dict[str, str]]


class CRAGEngine:
    """Cyclic CRAG graph backed by SqliteSaver + persistent ReviewStore."""

    def __init__(
        self,
        llm: LLMBackend,
        retriever: ThaiHybridRetriever | None = None,
        db_dir: Path | str | None = None,
    ) -> None:
        self.llm = llm
        self.retriever = retriever or ThaiHybridRetriever()
        self.db_dir = Path(db_dir) if db_dir else (Path(__file__).resolve().parent.parent / "data" / "runtime")
        self.db_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoint_db_path = self.db_dir / "crag_checkpoints.sqlite"
        self.review_db_path = self.db_dir / "review_queue.sqlite"

        self._cp_conn = sqlite3.connect(str(self.checkpoint_db_path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._cp_conn)
        self.checkpointer.setup()

        self.review_store = ReviewStore(self.review_db_path)
        self.graph = self._build_graph()

    def _append_trace(self, state: CRAGState, node: str, detail: str) -> list[dict[str, str]]:
        return list(state.get("trace", [])) + [{"node": node, "detail": detail}]

    def _node_input_guard(self, state: CRAGState) -> dict[str, Any]:
        raw_q = state["raw_query"]
        masked_q, redactions = mask_pii(raw_q)
        blocked, reason = check_prompt_injection(masked_q)
        if blocked:
            return {
                "masked_query": masked_q,
                "pii_redactions": redactions,
                "injection_blocked": True,
                "injection_reason": reason,
                "abstained": True,
                "abstain_reason": reason,
                "draft_answer": {
                    "answer_th": f"คำขอถูกปฏิเสธโดย Input Guardrail: {reason}",
                    "abstained": True,
                    "abstain_reason": reason,
                    "citations": [],
                    "requires_human_review": False,
                    "review_reason": "",
                },
                "status": "blocked",
                "parse_ok": True,
                "trace": self._append_trace(state, "input_guard", f"blocked ({len(redactions)} PII masked)"),
            }
        return {
            "masked_query": masked_q,
            "pii_redactions": redactions,
            "injection_blocked": False,
            "injection_reason": "",
            "parse_ok": True,
            "repaired_json": False,
            "trace": self._append_trace(state, "input_guard", f"clean ({len(redactions)} PII masked)"),
        }

    def _node_plan(self, state: CRAGState) -> dict[str, Any]:
        q = state["masked_query"]
        superseded_hint = detect_version_comparison_intent(q)
        high_risk_hint, risk_reason_hint = detect_high_risk(q)
        repaired_flag = bool(state.get("repaired_json", False))
        parse_ok = bool(state.get("parse_ok", True))

        try:
            plan = self.llm.plan_query(q, superseded_hint, high_risk_hint)
            repaired_flag = repaired_flag or bool(plan.get("_repaired", False))
            sub_queries = [sq.strip() for sq in plan.get("sub_queries", []) if sq.strip()] or [q]
            include_sup = bool(plan.get("include_superseded", False) or superseded_hint)
            is_hr = bool(plan.get("is_high_risk", False) or high_risk_hint)
            risk_reason = plan.get("risk_reason") or risk_reason_hint
            intent = plan.get("intent", "policy_qa")
        except Exception as exc:
            parse_ok = False
            sub_queries = [q]
            include_sup = superseded_hint
            is_hr = high_risk_hint
            risk_reason = risk_reason_hint or f"plan fallback: {exc}"
            intent = "policy_qa"

        return {
            "intent": intent,
            "include_superseded": include_sup,
            "high_risk": is_hr,
            "risk_reason": risk_reason,
            "sub_queries": sub_queries[:2],
            "prior_queries": sub_queries[:2],
            "rewrite_count": 0,
            "repair_count": 0,
            "parse_ok": parse_ok,
            "repaired_json": repaired_flag,
            "trace": self._append_trace(
                state,
                "plan_and_decompose",
                f"intent={intent}, include_superseded={include_sup}, high_risk={is_hr}, sub_queries={len(sub_queries[:2])}",
            ),
        }

    def _node_retrieve(self, state: CRAGState) -> dict[str, Any]:
        sub_queries = state.get("sub_queries") or [state["masked_query"]]
        include_sup = bool(state.get("include_superseded", False))
        seen: dict[str, dict[str, Any]] = {}
        for sq in sub_queries:
            for item in self.retriever.retrieve(sq, k=5, include_superseded=include_sup):
                cid = item["chunk_id"]
                if cid not in seen or item["score"] > seen[cid]["score"]:
                    seen[cid] = item
        merged = sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:5]
        return {
            "retrieved_chunks": merged,
            "trace": self._append_trace(
                state,
                "hybrid_retrieve",
                f"retrieved {len(merged)} chunks (include_superseded={include_sup})",
            ),
        }

    def _node_grade(self, state: CRAGState) -> dict[str, Any]:
        q = state["masked_query"]
        chunks = state.get("retrieved_chunks", [])
        repaired_flag = bool(state.get("repaired_json", False))
        parse_ok = bool(state.get("parse_ok", True))

        relevant: list[dict[str, Any]] = []
        try:
            graded = self.llm.grade_chunks(q, chunks)
            repaired_flag = repaired_flag or bool(graded.get("_repaired", False))
            rel_ids = {g["chunk_id"] for g in graded.get("grades", []) if g.get("relevant")}
            relevant = [c for c in chunks if c["chunk_id"] in rel_ids]
        except Exception:
            parse_ok = False
            relevant = chunks[:2]

        # Re-check high risk using retrieved relevant chunks
        is_hr = bool(state.get("high_risk", False))
        risk_reason = state.get("risk_reason", "")
        if not is_hr and relevant:
            hr2, rr2 = detect_high_risk(q, relevant)
            if hr2:
                is_hr = True
                risk_reason = rr2

        return {
            "relevant_chunks": relevant,
            "high_risk": is_hr,
            "risk_reason": risk_reason,
            "parse_ok": parse_ok,
            "repaired_json": repaired_flag,
            "trace": self._append_trace(
                state,
                "grade_documents",
                f"{len(relevant)}/{len(chunks)} chunks relevant",
            ),
        }

    def _node_rewrite(self, state: CRAGState) -> dict[str, Any]:
        q = state["masked_query"]
        prior = list(state.get("prior_queries", []))
        attempt = int(state.get("rewrite_count", 0)) + 1
        repaired_flag = bool(state.get("repaired_json", False))
        parse_ok = bool(state.get("parse_ok", True))

        try:
            rw = self.llm.rewrite_queries(q, prior, attempt)
            repaired_flag = repaired_flag or bool(rw.get("_repaired", False))
            new_queries = [x.strip() for x in rw.get("rewritten_queries", []) if x.strip()] or [q]
        except Exception:
            parse_ok = False
            new_queries = [f"{q} ระเบียบ กฎหมาย"]

        return {
            "sub_queries": new_queries[:2],
            "prior_queries": prior + new_queries[:2],
            "rewrite_count": attempt,
            "parse_ok": parse_ok,
            "repaired_json": repaired_flag,
            "trace": self._append_trace(state, "rewrite_query", f"attempt {attempt}: {new_queries[:2]}"),
        }

    def _node_synthesize(self, state: CRAGState) -> dict[str, Any]:
        q = state["masked_query"]
        relevant = state.get("relevant_chunks", [])
        is_hr = bool(state.get("high_risk", False))
        risk_reason = state.get("risk_reason", "")
        prior_report = state.get("grounding_report") or {}
        repair_issues = prior_report.get("issues") if state.get("repair_count", 0) > 0 else None
        repaired_flag = bool(state.get("repaired_json", False))
        parse_ok = bool(state.get("parse_ok", True))

        try:
            ans = self.llm.synthesize_answer(
                q,
                relevant,
                high_risk=is_hr,
                risk_reason=risk_reason,
                repair_issues=repair_issues,
            )
            repaired_flag = repaired_flag or bool(ans.get("_repaired", False))
            if ans.get("citations"):
                ans["citations"] = normalize_citations(ans["citations"], relevant)
            if is_hr and not ans.get("abstained"):
                ans["requires_human_review"] = True
                ans["review_reason"] = ans.get("review_reason") or risk_reason
        except Exception as exc:
            parse_ok = False
            ans = {
                "answer_th": f"ไม่สามารถสังเคราะห์คำตอบตามรูปแบบที่กำหนดได้: {exc}",
                "abstained": True,
                "abstain_reason": "structured_parse_error",
                "citations": [],
                "requires_human_review": is_hr,
                "review_reason": risk_reason,
            }

        return {
            "draft_answer": ans,
            "requires_human_review": bool(ans.get("requires_human_review", False) or is_hr),
            "review_reason": ans.get("review_reason") or risk_reason,
            "parse_ok": parse_ok,
            "repaired_json": repaired_flag,
            "trace": self._append_trace(
                state,
                "synthesize_with_citations",
                f"abstained={ans.get('abstained')}, citations={len(ans.get('citations', []))}",
            ),
        }

    def _node_verify(self, state: CRAGState) -> dict[str, Any]:
        draft = state.get("draft_answer") or {}
        relevant = state.get("relevant_chunks", [])
        include_sup = bool(state.get("include_superseded", False))
        is_hr = bool(state.get("high_risk", False))

        ans_obj = PolicyAnswer.model_validate(
            {
                "answer_th": draft.get("answer_th", ""),
                "abstained": bool(draft.get("abstained", False)),
                "abstain_reason": draft.get("abstain_reason", ""),
                "citations": draft.get("citations", []),
                "requires_human_review": bool(draft.get("requires_human_review", False)),
                "review_reason": draft.get("review_reason", ""),
            }
        )
        report = run_deterministic_verify(
            ans_obj,
            relevant,
            include_superseded=include_sup,
            high_risk=is_hr,
            query=state.get("masked_query", ""),
        )
        repair_count = int(state.get("repair_count", 0))
        if not report.passed:
            repair_count += 1

        return {
            "grounding_report": report.model_dump(),
            "repair_count": repair_count,
            "trace": self._append_trace(
                state,
                "verify_grounding",
                f"passed={report.passed}, issues={report.issues}",
            ),
        }

    def _node_abstain(self, state: CRAGState) -> dict[str, Any]:
        report = state.get("grounding_report") or {}
        issues = report.get("issues", [])
        reason = (
            "ไม่พบหลักฐานที่เพียงพอในคลังระเบียบบริษัทและเอกสารกฎหมายอ้างอิง"
            if not issues
            else f"ไม่สามารถยืนยันความถูกต้องของคำตอบตามเกณฑ์ Grounding: {'; '.join(issues)}"
        )
        is_hr = bool(state.get("high_risk", False))
        msg = (
            "ขออภัย ระบบไม่สามารถตอบคำถามนี้ได้อย่างมั่นใจเนื่องจากหลักฐานในคลังเอกสารไม่เพียงพอหรือไม่ผ่านการตรวจสอบอ้างอิง "
            "กรุณาติดต่อฝ่าย HR หรือฝ่ายกฎหมายโดยตรง"
        )
        return {
            "draft_answer": {
                "answer_th": msg,
                "abstained": True,
                "abstain_reason": reason,
                "citations": [],
                "requires_human_review": is_hr,
                "review_reason": state.get("risk_reason", ""),
            },
            "abstained": True,
            "abstain_reason": reason,
            "citations": [],
            "status": "abstained",
            "trace": self._append_trace(state, "abstain_or_escalate", reason),
        }

    def _node_human_review(self, state: CRAGState) -> dict[str, Any]:
        draft = state.get("draft_answer") or {}
        review_id = state.get("review_id") or f"rev-{uuid.uuid4().hex[:10]}"
        thread_id = state["thread_id"]
        review_reason = state.get("review_reason") or state.get("risk_reason") or "High-risk HR/Legal/PDPA query"
        citations = draft.get("citations", [])

        self.review_store.create_or_get_pending(
            review_id=review_id,
            thread_id=thread_id,
            query=state["masked_query"],
            draft_answer=draft.get("answer_th", ""),
            citations=citations,
            review_reason=review_reason,
        )

        # Pause graph cleanly via LangGraph interrupt() persisted in SqliteSaver
        decision_payload = interrupt(
            {
                "review_id": review_id,
                "thread_id": thread_id,
                "query": state["masked_query"],
                "draft_answer": draft.get("answer_th", ""),
                "review_reason": review_reason,
                "citations": citations,
            }
        )

        decision = decision_payload.get("decision", "approved")
        reviewer_note = decision_payload.get("reviewer_note", "")
        final_text = decision_payload.get("final_answer") or draft.get("answer_th", "")
        updated_draft = dict(draft)
        updated_draft["answer_th"] = final_text
        next_status = "rejected" if decision == "rejected" else "completed"

        return {
            "review_id": review_id,
            "review_decision": decision,
            "reviewer_note": reviewer_note,
            "draft_answer": updated_draft,
            "status": next_status,
            "trace": self._append_trace(
                state,
                "human_review_interrupt",
                f"resumed with decision={decision} ({review_id})",
            ),
        }

    def _node_finalize(self, state: CRAGState) -> dict[str, Any]:
        draft = state.get("draft_answer") or {}
        base_ans = draft.get("answer_th", "")
        abstained = bool(draft.get("abstained", state.get("abstained", False)))
        status = state.get("status") or ("abstained" if abstained else "completed")
        final_with_disclaimer = f"{base_ans}\n\n{DISCLAIMER_TH}" if base_ans else DISCLAIMER_TH
        return {
            "final_answer": final_with_disclaimer,
            "abstained": abstained,
            "abstain_reason": draft.get("abstain_reason", state.get("abstain_reason", "")),
            "citations": draft.get("citations", []),
            "status": status,
            "trace": self._append_trace(state, "finalize_response", f"status={status}"),
        }

    def _route_after_guard(self, state: CRAGState) -> Literal["blocked", "clean"]:
        return "blocked" if state.get("injection_blocked") else "clean"

    def _route_after_grade(self, state: CRAGState) -> Literal["sufficient", "rewrite", "abstain"]:
        if state.get("relevant_chunks"):
            return "sufficient"
        if int(state.get("rewrite_count", 0)) < 2 and state.get("intent") != "out_of_scope":
            return "rewrite"
        return "abstain"

    def _route_after_verify(
        self, state: CRAGState
    ) -> Literal["repair", "abstain", "hitl", "finalize"]:
        report = state.get("grounding_report") or {}
        if not report.get("passed", False):
            if int(state.get("repair_count", 0)) <= 1:
                return "repair"
            return "abstain"

        draft = state.get("draft_answer") or {}
        if draft.get("abstained"):
            return "finalize"

        if state.get("requires_human_review") and state.get("enable_hitl", True):
            return "hitl"
        return "finalize"

    def _build_graph(self):
        builder = StateGraph(CRAGState)
        builder.add_node("input_guard", self._node_input_guard)
        builder.add_node("plan_and_decompose", self._node_plan)
        builder.add_node("hybrid_retrieve", self._node_retrieve)
        builder.add_node("grade_documents", self._node_grade)
        builder.add_node("rewrite_query", self._node_rewrite)
        builder.add_node("synthesize_with_citations", self._node_synthesize)
        builder.add_node("verify_grounding", self._node_verify)
        builder.add_node("abstain_or_escalate", self._node_abstain)
        builder.add_node("human_review_interrupt", self._node_human_review)
        builder.add_node("finalize_response", self._node_finalize)

        builder.add_edge(START, "input_guard")
        builder.add_conditional_edges(
            "input_guard",
            self._route_after_guard,
            {"blocked": "finalize_response", "clean": "plan_and_decompose"},
        )
        builder.add_edge("plan_and_decompose", "hybrid_retrieve")
        builder.add_edge("hybrid_retrieve", "grade_documents")
        builder.add_conditional_edges(
            "grade_documents",
            self._route_after_grade,
            {
                "sufficient": "synthesize_with_citations",
                "rewrite": "rewrite_query",
                "abstain": "abstain_or_escalate",
            },
        )
        builder.add_edge("rewrite_query", "hybrid_retrieve")
        builder.add_edge("synthesize_with_citations", "verify_grounding")
        builder.add_conditional_edges(
            "verify_grounding",
            self._route_after_verify,
            {
                "repair": "synthesize_with_citations",
                "abstain": "abstain_or_escalate",
                "hitl": "human_review_interrupt",
                "finalize": "finalize_response",
            },
        )
        builder.add_edge("abstain_or_escalate", "finalize_response")
        builder.add_edge("human_review_interrupt", "finalize_response")
        builder.add_edge("finalize_response", END)

        return builder.compile(checkpointer=self.checkpointer)

    def ask(
        self,
        query: str,
        thread_id: str | None = None,
        enable_hitl: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        tid = thread_id or f"thr-{uuid.uuid4().hex[:10]}"
        rid = f"rev-{tid}"
        config = {"configurable": {"thread_id": tid}}

        initial_state: CRAGState = {
            "thread_id": tid,
            "review_id": rid,
            "enable_hitl": enable_hitl,
            "raw_query": query,
            "trace": [],
        }
        result = self.graph.invoke(initial_state, config=config)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return self._format_output(tid, result, latency_ms)

    def resume_review(
        self,
        review_id: str,
        decision: str,
        reviewer_note: str = "",
        edited_answer: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ticket = self.review_store.decide_review(
            review_id=review_id,
            decision=decision,
            reviewer_note=reviewer_note,
            edited_answer=edited_answer,
        )
        config = {"configurable": {"thread_id": ticket["thread_id"]}}
        result = self.graph.invoke(
            Command(
                resume={
                    "decision": ticket["status"],
                    "reviewer_note": ticket["reviewer_note"],
                    "final_answer": ticket["final_answer"],
                }
            ),
            config=config,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        out = self._format_output(ticket["thread_id"], result, latency_ms)
        out["review_ticket"] = ticket
        return out

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        values = dict(snapshot.values) if snapshot and snapshot.values else {}
        if not values:
            return {"thread_id": thread_id, "status": "not_found"}
        if snapshot.next:
            values["__interrupt__"] = True
        return self._format_output(thread_id, values, latency_ms=0.0)

    def _format_output(self, thread_id: str, state: dict[str, Any], latency_ms: float) -> dict[str, Any]:
        is_interrupted = bool(state.get("__interrupt__"))
        draft = state.get("draft_answer") or {}
        if is_interrupted:
            status = "waiting_review"
            answer_th = (
                f"[รอการอนุมัติจากฝ่าย HR/Legal: {state.get('review_reason', '')}]\n\n"
                f"ร่างคำตอบเบื้องต้น:\n{draft.get('answer_th', '')}\n\n{DISCLAIMER_TH}"
            )
        else:
            status = state.get("status", "completed")
            answer_th = state.get("final_answer") or draft.get("answer_th", "")

        return {
            "mode": "crag",
            "thread_id": thread_id,
            "review_id": state.get("review_id", ""),
            "status": status,
            "query": state.get("raw_query", ""),
            "masked_query": state.get("masked_query", ""),
            "answer_th": answer_th,
            "raw_answer_th": draft.get("answer_th", ""),
            "abstained": bool(state.get("abstained", draft.get("abstained", False))),
            "abstain_reason": state.get("abstain_reason", draft.get("abstain_reason", "")),
            "citations": state.get("citations", draft.get("citations", [])),
            "retrieved_chunks": state.get("retrieved_chunks", []),
            "relevant_chunks": state.get("relevant_chunks", []),
            "grounding_report": state.get("grounding_report", {}),
            "requires_human_review": bool(state.get("requires_human_review", False)),
            "review_reason": state.get("review_reason", ""),
            "review_decision": state.get("review_decision", ""),
            "reviewer_note": state.get("reviewer_note", ""),
            "injection_blocked": bool(state.get("injection_blocked", False)),
            "pii_redactions": state.get("pii_redactions", []),
            "rewrite_count": int(state.get("rewrite_count", 0)),
            "repair_count": int(state.get("repair_count", 0)),
            "parse_ok": bool(state.get("parse_ok", True)),
            "repaired_json": bool(state.get("repaired_json", False)),
            "trace": state.get("trace", []),
            "latency_ms": latency_ms,
        }

    def close(self) -> None:
        self.review_store.close()
        try:
            self._cp_conn.close()
        except Exception:
            pass
