"""Local Ollama adapter, structured-output helper, and MockLLMBackend."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

# Enforce local-only 0 THB execution (disable LangSmith & proxy for localhost)
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
existing_no_proxy = os.environ.get("NO_PROXY", "")
for host in ("127.0.0.1", "localhost"):
    if host not in existing_no_proxy:
        existing_no_proxy = f"{existing_no_proxy},{host}".strip(",")
os.environ["NO_PROXY"] = existing_no_proxy

DEFAULT_MODEL = os.getenv("CRAG_MODEL", "typhoon25-4b-chatml")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def strip_think_tags(text: str) -> str:
    """Remove Qwen3 <think>...</think> reasoning blocks if emitted."""
    if not text:
        return ""
    return _THINK_RE.sub("", text).strip()


def extract_json_block(text: str) -> str:
    """Extract the first valid-looking JSON object from model output."""
    cleaned = strip_think_tags(text)
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        return cleaned

    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : idx + 1]
    return cleaned[start:]


def get_chat_model(
    model_name: str | None = None,
    temperature: float = 0.0,
    json_mode: bool = False,
) -> ChatOllama:
    """Create a local ChatOllama instance bypassing system proxies."""
    kwargs: dict[str, Any] = {
        "model": model_name or DEFAULT_MODEL,
        "base_url": OLLAMA_BASE_URL,
        "temperature": temperature,
        "num_ctx": 8192,
        "num_predict": 1024,
        "client_kwargs": {"trust_env": False, "timeout": 120.0},
        "async_client_kwargs": {"trust_env": False, "timeout": 120.0},
    }
    if json_mode:
        kwargs["format"] = "json"
    return ChatOllama(**kwargs)


def invoke_structured(
    llm: ChatOllama,
    system_prompt: str,
    user_prompt: str,
    schema_cls: Type[T],
    retries: int = 1,
) -> tuple[T, bool]:
    """Invoke ChatOllama and parse into a Pydantic schema with 1 repair retry.

    Returns (parsed_model, used_fallback_or_repaired).
    """
    schema_json = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
    full_system = (
        f"{system_prompt}\n\n"
        f"ตอบกลับเป็น JSON ที่ถูกต้องตาม JSON Schema นี้เท่านั้น ห้ามมีข้อความอื่นนอกเหนือจาก JSON:\n"
        f"{schema_json}"
    )

    last_error = ""
    raw_text = ""
    for attempt in range(retries + 1):
        prompt_to_send = user_prompt
        if attempt > 0:
            prompt_to_send = (
                f"{user_prompt}\n\n"
                f"[คำสั่งแก้ไข JSON] ผลลัพธ์ก่อนหน้าไม่ตรง Schema ({last_error}). "
                f"กรุณาตอบใหม่เป็น JSON Object เดียวที่ถูกต้องครบทุกฟิลด์เท่านั้น:\n{raw_text[:800]}"
            )
        resp = llm.invoke(
            [
                SystemMessage(content=full_system),
                HumanMessage(content=prompt_to_send),
            ]
        )
        raw_text = resp.content if isinstance(resp.content, str) else str(resp.content)
        candidate = extract_json_block(raw_text)
        try:
            data = json.loads(candidate)
            return schema_cls.model_validate(data), attempt > 0
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)[:300]

    raise ValueError(f"Failed to parse {schema_cls.__name__} after {retries + 1} attempts: {last_error}")


class LLMBackend(Protocol):
    model_name: str

    def plan_query(self, query: str, include_superseded_hint: bool, high_risk_hint: bool) -> dict[str, Any]:
        ...

    def grade_chunks(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        ...

    def rewrite_queries(self, query: str, prior_queries: list[str], attempt: int) -> dict[str, Any]:
        ...

    def synthesize_answer(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        high_risk: bool,
        risk_reason: str,
        repair_issues: list[str] | None = None,
    ) -> dict[str, Any]:
        ...

    def naive_answer(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        ...


class OllamaLLMBackend:
    """Real local Ollama backend using ChatOllama + structured JSON parsing."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or DEFAULT_MODEL
        self.json_llm = get_chat_model(self.model_name, temperature=0.0, json_mode=True)

    def plan_query(self, query: str, include_superseded_hint: bool, high_risk_hint: bool) -> dict[str, Any]:
        from app.schemas import QueryPlan

        system = (
            "คุณคือผู้วางแผนค้นหาเอกสารระเบียบบริษัทและกฎหมายแรงงาน/PDPA ไทย "
            "วิเคราะห์เจตนา แยกคำถามย่อยที่สั้นกระชับ 1-2 ข้อสำหรับค้นหาในคลังเอกสาร "
            "ถ้าถามเปรียบเทียบฉบับเก่าปี 2023 ให้ตั้ง include_superseded=true "
            "ถ้าเป็นเรื่องเลิกจ้าง ค่าชดเชย ลงโทษทางวินัย หรือข้อมูลส่วนบุคคล/PDPA รั่วไหล ให้ตั้ง is_high_risk=true"
        )
        user = (
            f"คำถามพนักงาน: {query}\n"
            f"คำใบ้ระบบ: include_superseded_hint={include_superseded_hint}, high_risk_hint={high_risk_hint}"
        )
        parsed, repaired = invoke_structured(self.json_llm, system, user, QueryPlan, retries=1)
        out = parsed.model_dump()
        out["_repaired"] = repaired
        return out

    def grade_chunks(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        from app.schemas import BatchGradeResult

        system = (
            "คุณคือผู้ตรวจความเกี่ยวข้องของเอกสาร (Document Grader) สำหรับระบบ CRAG "
            "ให้ประเมินแต่ละ chunk ว่ามีข้อมูลที่ช่วยตอบคำถามได้จริงหรือไม่ "
            "ให้ relevant=true เฉพาะ chunk ที่มีข้อเท็จจริงหรือเงื่อนไขที่เกี่ยวข้องตรงประเด็น"
        )
        formatted = []
        for c in chunks:
            formatted.append(
                f"- chunk_id: {c['chunk_id']} | doc_id: {c['doc_id']} | status: {c['status']} | title: {c['title']}\n"
                f"  content: {c['content'][:700]}"
            )
        user = f"คำถาม: {query}\n\nรายการเอกสารที่ค้นพบ:\n" + "\n".join(formatted)
        parsed, repaired = invoke_structured(self.json_llm, system, user, BatchGradeResult, retries=1)
        out = parsed.model_dump()
        out["_repaired"] = repaired
        return out

    def rewrite_queries(self, query: str, prior_queries: list[str], attempt: int) -> dict[str, Any]:
        from app.schemas import RewriteResult

        system = (
            "คุณคือผู้ปรับปรุงคำค้นหาภาษาไทยและศัพท์กฎหมายแรงงาน/PDPA/HR "
            "สร้างคำค้นใหม่ 1-2 ข้อที่ขยายคำพ้องความหมาย ชื่อมาตรา หรือคำสำคัญในระเบียบบริษัท "
            "ห้ามซ้ำกับคำค้นเดิม"
        )
        user = f"คำถามเดิม: {query}\nคำค้นที่ใช้ไปแล้ว: {prior_queries}\nรอบที่: {attempt}"
        parsed, repaired = invoke_structured(self.json_llm, system, user, RewriteResult, retries=1)
        out = parsed.model_dump()
        out["_repaired"] = repaired
        return out

    def synthesize_answer(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        high_risk: bool,
        risk_reason: str,
        repair_issues: list[str] | None = None,
    ) -> dict[str, Any]:
        from app.schemas import PolicyAnswer

        system = (
            "คุณคือผู้ช่วยตอบคำถามระเบียบบริษัทและกฎหมายแรงงาน/PDPA ไทยที่ต้องยึดหลักฐานจากเอกสารเท่านั้น\n"
            "กติกาเข้มงวด:\n"
            "1. ตอบเป็นภาษาไทยที่ชัดเจน กระชับ ใช้เฉพาะข้อเท็จจริงและตัวเลขที่ปรากฏในเอกสารอ้างอิงเท่านั้น ห้ามเดาหรือแต่งตัวเลขเอง\n"
            "2. ต้องระบุ citations อย่างน้อย 1 รายการโดยใช้ chunk_id, doc_id, title, version, status ตรงตามเอกสารที่ให้ และคัด quote สั้นๆ จากเอกสารจริง\n"
            "3. หากเอกสารไม่เพียงพอต่อการตอบคำถามนี้ ให้ตั้ง abstained=true และอธิบายใน abstain_reason\n"
            "4. ถ้า high_risk=true ให้ตั้ง requires_human_review=true และระบุ review_reason"
        )
        formatted = []
        for c in chunks:
            formatted.append(
                f"[{c['chunk_id']}] doc_id={c['doc_id']} | title={c['title']} | version={c.get('version','')} | status={c['status']}\n"
                f"{c['content']}"
            )
        repair_note = ""
        if repair_issues:
            repair_note = "\n\n[ข้อผิดพลาดที่ต้องแก้ไขจากรอบก่อน]: " + "; ".join(repair_issues)
        valid_ids = [c["chunk_id"] for c in chunks]
        user = (
            f"คำถาม: {query}\n"
            f"high_risk={high_risk}, risk_reason={risk_reason}{repair_note}\n"
            f"รายการ chunk_id ที่อนุญาตให้อ้างอิง (ต้องคัดลอกตรงตัวอักษร): {valid_ids}\n\n"
            f"เอกสารอ้างอิงที่ผ่านการคัดกรอง:\n" + "\n---\n".join(formatted)
        )
        parsed, repaired = invoke_structured(self.json_llm, system, user, PolicyAnswer, retries=1)
        out = parsed.model_dump()
        out["_repaired"] = repaired
        return out

    def naive_answer(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        from app.schemas import PolicyAnswer

        system = (
            "คุณคือผู้ช่วยตอบคำถามระเบียบบริษัท ตอบคำถามพนักงานเป็นภาษาไทยจากเอกสารที่ให้ "
            "และระบุ citations ตามเอกสารที่อ้างอิง"
        )
        formatted = []
        for c in chunks:
            formatted.append(
                f"[{c['chunk_id']}] doc_id={c['doc_id']} | title={c['title']} | version={c.get('version','')} | status={c['status']}\n"
                f"{c['content']}"
            )
        valid_ids = [c["chunk_id"] for c in chunks]
        user = (
            f"คำถาม: {query}\n"
            f"รายการ chunk_id ที่อนุญาตให้อ้างอิง (ต้องคัดลอกตรงตัวอักษร): {valid_ids}\n\n"
            f"เอกสาร:\n" + "\n---\n".join(formatted)
        )
        parsed, repaired = invoke_structured(self.json_llm, system, user, PolicyAnswer, retries=1)
        out = parsed.model_dump()
        out["_repaired"] = repaired
        return out


class MockLLMBackend:
    """Deterministic local mock backend for unit tests & CRAG_LLM_MODE=mock E2E tests."""

    def __init__(self, model_name: str = "mock-crag-llm", fail_first_grounding: bool = False) -> None:
        self.model_name = model_name
        self.fail_first_grounding = fail_first_grounding
        self._synth_calls = 0

    def plan_query(self, query: str, include_superseded_hint: bool, high_risk_hint: bool) -> dict[str, Any]:
        intent = "comparison" if include_superseded_hint else "policy_qa"
        if any(k in query for k in ("โบนัส", "หุ้น", "สวัสดิการรถประจำตำแหน่ง", "ภาษีคริปโต")):
            intent = "out_of_scope"
        return {
            "intent": intent,
            "include_superseded": include_superseded_hint,
            "is_high_risk": high_risk_hint,
            "risk_reason": "ตรวจพบประเด็นความเสี่ยงสูงด้านวินัย/เลิกจ้าง/PDPA" if high_risk_hint else "",
            "sub_queries": [query],
            "_repaired": False,
        }

    def grade_chunks(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        from app.retriever import tokenize_thai_hybrid

        q_lower = query.lower()
        q_tokens = [t for t in tokenize_thai_hybrid(q_lower) if len(t) >= 3]
        grades = []
        for c in chunks:
            content_lower = (c["content"] + " " + c["title"]).lower()
            hits = sum(1 for t in set(q_tokens) if t in content_lower)
            relevant = hits >= 2 and "ไม่พบในคลัง" not in q_lower
            if "โบนัส" in q_lower or "คริปโต" in q_lower or "งบประมาณทีมฟุตบอล" in q_lower:
                relevant = False
            grades.append(
                {
                    "chunk_id": c["chunk_id"],
                    "relevant": relevant,
                    "reason": "พบเนื้อหาตรงคำถาม" if relevant else "ไม่พบข้อมูลที่ตอบคำถามได้โดยตรง",
                }
            )
        return {"grades": grades, "_repaired": False}

    def rewrite_queries(self, query: str, prior_queries: list[str], attempt: int) -> dict[str, Any]:
        expansions = {
            "หยุดพักร้อน": "วันลาพักร้อนประจำปี สิทธิการลา",
            "ทำงานที่บ้าน": "Work from Home WFH อนุมัติล่วงหน้า",
            "ข้อมูลรั่ว": "เหตุละเมิดข้อมูลส่วนบุคคล PDPA 72 ชั่วโมง",
            "ไล่ออก": "ค่าชดเชย เลิกจ้าง มาตรา 118",
        }
        rewritten = query
        for k, v in expansions.items():
            if k in query:
                rewritten = f"{query} {v}"
                break
        if rewritten in prior_queries:
            rewritten = f"{query} ระเบียบบริษัท กฎหมายแรงงาน"
        return {"rewritten_queries": [rewritten], "rationale": f"ขยายคำค้นรอบที่ {attempt}", "_repaired": False}

    def synthesize_answer(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        high_risk: bool,
        risk_reason: str,
        repair_issues: list[str] | None = None,
    ) -> dict[str, Any]:
        self._synth_calls += 1
        if self.fail_first_grounding and self._synth_calls == 1 and not repair_issues:
            # Intentionally emit an ungrounded citation & hallucinated number to exercise repair loop
            return {
                "answer_th": "พนักงานได้รับสิทธิพิเศษ 999 วันต่อปีตามนโยบายสมมติ",
                "abstained": False,
                "abstain_reason": "",
                "citations": [
                    {
                        "chunk_id": "FAKE-CHUNK::S99",
                        "doc_id": "FAKE-DOC",
                        "title": "Fake Policy",
                        "version": "1.0",
                        "status": "active",
                        "quote": "ไม่ปรากฏในเอกสาร",
                    }
                ],
                "requires_human_review": high_risk,
                "review_reason": risk_reason,
                "_repaired": False,
            }

        if not chunks:
            return {
                "answer_th": "ไม่พบข้อมูลที่ยืนยันได้ในคลังระเบียบบริษัทและเอกสารกฎหมายอ้างอิง",
                "abstained": True,
                "abstain_reason": "ไม่มีเอกสารอ้างอิงที่เกี่ยวข้อง",
                "citations": [],
                "requires_human_review": high_risk,
                "review_reason": risk_reason,
                "_repaired": False,
            }

        top = chunks[0]
        first_line = next((ln.strip() for ln in top["content"].splitlines() if ln.strip() and not ln.startswith("#")), "")
        citations = []
        summary_parts = []
        for c in chunks[:2]:
            snippet = next((ln.strip() for ln in c["content"].splitlines() if ln.strip() and not ln.startswith("#")), c["content"][:120])
            summary_parts.append(f"ตามเอกสาร {c['title']} ({c['doc_id']}): {snippet}")
            citations.append(
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "version": str(c.get("version", "")),
                    "status": c.get("status", "active"),
                    "quote": snippet[:180],
                }
            )
        answer_th = "\n".join(summary_parts) if summary_parts else first_line
        return {
            "answer_th": answer_th,
            "abstained": False,
            "abstain_reason": "",
            "citations": citations,
            "requires_human_review": high_risk,
            "review_reason": risk_reason if high_risk else "",
            "_repaired": False,
        }

    def naive_answer(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        return self.synthesize_answer(query, chunks, high_risk=False, risk_reason="")
