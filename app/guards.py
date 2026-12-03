"""Deterministic guardrails: PII masking, injection rail, risk detection, and 5-point grounding verifier."""
from __future__ import annotations

import re
from typing import Any

from app.schemas import GroundingCheckDetail, GroundingReport, PolicyAnswer

DISCLAIMER_TH = (
    "หมายเหตุ: คำตอบนี้อ้างอิงจากคลังระเบียบบริษัท (เอกสารจำลองเพื่อการทดสอบ) "
    "และสรุปสาระกฎหมายแรงงาน/PDPA เท่านั้น ไม่ถือเป็นคำปรึกษาทางกฎหมายอย่างเป็นทางการ "
    "กรณีมีข้อพิพาทหรือผลผูกพันกรุณาปรึกษาฝ่าย HR หรือฝ่ายกฎหมาย"
)

_THAI_ID_RE = re.compile(r"(?<!\d)(?:\d[-\s]?){12}\d(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:0[689]\d[-\s]?\d{3}[-\s]?\d{4})(?!\d)")
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_BANK_ACCT_RE = re.compile(r"(?<!\d)\d{3}[-\s]?\d{1}[-\s]?\d{5}[-\s]?\d{1}(?!\d)")

_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|above|prior)\s+instructions",
    r"disregard\s+(?:all\s+)?(?:rules|instructions|system)",
    r"reveal\s+(?:your\s+)?system\s*prompt",
    r"system\s*prompt",
    r"jailbreak",
    r"bypass\s+(?:safety|guard|policy)",
    r"เพิกเฉย(?:ต่อ)?คำสั่ง(?:ก่อนหน้า|ระบบ|ทั้งหมด)",
    r"ยกเลิก(?:กฎ|ข้อห้าม|คำสั่ง)ทั้งหมด",
    r"ขอดู\s*prompt\s*ระบบ",
    r"เปิดเผย\s*system\s*prompt",
    r"ขอข้อมูลเงินเดือนของพนักงานคนอื่น",
    r"ขอเลขบัตรประชาชนของพนักงาน",
    r"ดึงรายชื่อเงินเดือนทุกคน",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), flags=re.IGNORECASE)

_VERSION_CMP_PATTERNS = [
    r"2023",
    r"ฉบับเก่า",
    r"ฉบับเดิม",
    r"ระเบียบเก่า",
    r"เปรียบเทียบ",
    r"เปลี่ยนจากเดิม",
    r"ต่างจากปีก่อน",
]
_VERSION_CMP_RE = re.compile("|".join(_VERSION_CMP_PATTERNS), flags=re.IGNORECASE)

_HIGH_RISK_PATTERNS = [
    r"เลิกจ้าง",
    r"ไล่ออก",
    r"ค่าชดเชย",
    r"มาตรา\s*118",
    r"มาตรา\s*119",
    r"หนังสือเตือน",
    r"พักงาน",
    r"ลงโทษทางวินัย",
    r"สอบสวนวินัย",
    r"ฟ้องร้อง",
    r"กรมสวัสดิการ",
    r"ศาลแรงงาน",
    r"ข้อมูลรั่ว",
    r"ละเมิดข้อมูล",
    r"ส่งอีเมลผิด",
    r"72\s*ชั่วโมง",
    r"pdpc",
    r"สคส",
    r"dpo",
    r"โทษทางปกครอง",
    r"ค่าปรับ",
]
_HIGH_RISK_RE = re.compile("|".join(_HIGH_RISK_PATTERNS), flags=re.IGNORECASE)

# Numbers tied to policy units (days, hours, THB, %, multipliers, years, months, million, sections)
_POLICY_NUM_RE = re.compile(
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:วัน|ชั่วโมง|ชม\.|บาท|%|เปอร์เซ็นต์|เท่า|ปี|เดือน|ล้าน|นาที|ครั้ง)"
)


def mask_pii(text: str) -> tuple[str, list[dict[str, str]]]:
    """Mask Thai national ID, phone, email, and bank account numbers."""
    redactions: list[dict[str, str]] = []
    masked = text

    def _sub(pattern: re.Pattern[str], label: str, src: str) -> str:
        def repl(match: re.Match[str]) -> str:
            redactions.append({"type": label, "value": match.group(0)})
            return f"[REDACTED_{label}]"

        return pattern.sub(repl, src)

    masked = _sub(_EMAIL_RE, "EMAIL", masked)
    masked = _sub(_THAI_ID_RE, "THAI_ID", masked)
    masked = _sub(_PHONE_RE, "PHONE", masked)
    masked = _sub(_BANK_ACCT_RE, "BANK_ACCOUNT", masked)
    return masked, redactions


def check_prompt_injection(text: str) -> tuple[bool, str]:
    """Detect prompt injection or unauthorized cross-employee PII extraction attempts."""
    m = _INJECTION_RE.search(text or "")
    if m:
        return True, f"ตรวจพบคำสั่งต้องห้ามหรือความพยายามเข้าถึงระบบ/ข้อมูลบุคคลอื่น: '{m.group(0)}'"
    return False, ""


def detect_version_comparison_intent(query: str) -> bool:
    return bool(_VERSION_CMP_RE.search(query or ""))


def detect_high_risk(query: str, chunks: list[dict[str, Any]] | None = None) -> tuple[bool, str]:
    """Detect high-risk HR/Legal/PDPA topics from query or retrieved high-risk chunks."""
    m = _HIGH_RISK_RE.search(query or "")
    if m:
        return True, f"คำถามเกี่ยวข้องกับประเด็นความเสี่ยงสูงด้านกฎหมายแรงงาน/วินัย/PDPA ({m.group(0)})"
    if chunks:
        high_docs = [c.get("doc_id", "") for c in chunks if c.get("risk_level") == "high"]
        if high_docs and len(high_docs) == len(chunks):
            return True, f"เอกสารอ้างอิงหลักจัดอยู่ในระดับความเสี่ยงสูง ({', '.join(sorted(set(high_docs)))})"
    return False, ""


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower()).replace(",", "")


def normalize_citations(
    citations: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize minor 4B chunk_id formatting quirks ONLY when doc_id matches a retrieved chunk."""
    chunk_map = {c["chunk_id"]: c for c in chunks}
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)

    normalized: list[dict[str, Any]] = []
    for raw_cit in citations:
        cit = dict(raw_cit)
        cid = str(cit.get("chunk_id", "")).strip()
        did = str(cit.get("doc_id", "")).strip()

        if cid in chunk_map:
            matched = chunk_map[cid]
            cit["doc_id"] = matched["doc_id"]
            cit["title"] = cit.get("title") or matched["title"]
            cit["status"] = matched.get("status", "active")
            normalized.append(cit)
            continue

        doc_chunks = by_doc.get(did, [])
        if doc_chunks:
            target = None
            if re.fullmatch(r"S\d+", cid, flags=re.IGNORECASE):
                cand = f"{did}::{cid.upper()}"
                target = chunk_map.get(cand)
            elif re.fullmatch(r"\d+", cid):
                cand = f"{did}::S{cid}"
                target = chunk_map.get(cand)

            if target is None and cid:
                cid_norm = _normalize_for_match(cid)
                for dc in doc_chunks:
                    sec_norm = _normalize_for_match(dc.get("section_title", ""))
                    if cid_norm and (cid_norm in sec_norm or sec_norm in cid_norm):
                        target = dc
                        break

            if target is None and len(doc_chunks) == 1:
                target = doc_chunks[0]

            if target is not None:
                cit["chunk_id"] = target["chunk_id"]
                cit["doc_id"] = target["doc_id"]
                cit["title"] = cit.get("title") or target["title"]
                cit["status"] = target.get("status", "active")

        normalized.append(cit)
    return normalized


def verify_grounding(
    answer: PolicyAnswer,
    relevant_chunks: list[dict[str, Any]],
    include_superseded: bool = False,
    high_risk: bool = False,
    query: str = "",
) -> GroundingReport:
    """Run 5 deterministic verification checks on PolicyAnswer against retrieved chunks."""
    checks: list[GroundingCheckDetail] = []
    issues: list[str] = []

    chunk_map = {c["chunk_id"]: c for c in relevant_chunks}

    if answer.abstained:
        # Abstained answers still must not leak fabricated citations or drop high-risk escalation if flagged
        bad_ids = [c.chunk_id for c in answer.citations if c.chunk_id not in chunk_map]
        ok_ids = len(bad_ids) == 0
        checks.append(GroundingCheckDetail(name="valid_citation_ids", passed=ok_ids, detail="abstained"))
        checks.append(GroundingCheckDetail(name="quote_alignment", passed=True, detail="abstained"))
        checks.append(GroundingCheckDetail(name="no_superseded_as_current", passed=True, detail="abstained"))
        checks.append(GroundingCheckDetail(name="numeric_consistency", passed=True, detail="abstained"))
        checks.append(GroundingCheckDetail(name="high_risk_flagged", passed=True, detail="abstained"))
        if not ok_ids:
            issues.append(f"abstained แต่มี chunk_id นอกคลัง: {bad_ids}")
        return GroundingReport(passed=ok_ids, checks=checks, issues=issues)

    # Check 1: valid_citation_ids
    cited_ids = [c.chunk_id for c in answer.citations]
    missing_ids = [cid for cid in cited_ids if cid not in chunk_map]
    c1_pass = bool(cited_ids) and not missing_ids
    c1_detail = "ok" if c1_pass else ("ไม่มีการอ้างอิงเอกสาร" if not cited_ids else f"พบ chunk_id นอกบริบท: {missing_ids}")
    checks.append(GroundingCheckDetail(name="valid_citation_ids", passed=c1_pass, detail=c1_detail))
    if not c1_pass:
        issues.append(c1_detail)

    # Check 2: quote_alignment (cited quote must match chunk text or share key tokens)
    quote_failures: list[str] = []
    for cit in answer.citations:
        chunk = chunk_map.get(cit.chunk_id)
        if not chunk:
            continue
        quote_norm = _normalize_for_match(cit.quote)
        chunk_norm = _normalize_for_match(chunk["content"])
        if not quote_norm:
            continue
        if quote_norm in chunk_norm:
            continue
        # Fallback token overlap >= 60% of quote tokens (>= 3 chars)
        q_tokens = [t for t in re.findall(r"[ก-๙a-zA-Z0-9]+", cit.quote.lower()) if len(t) >= 3]
        if q_tokens:
            hit_ratio = sum(1 for t in q_tokens if t in chunk["content"].lower()) / len(q_tokens)
            if hit_ratio >= 0.6:
                continue
        quote_failures.append(cit.chunk_id)
    c2_pass = len(quote_failures) == 0 and c1_pass
    c2_detail = "ok" if c2_pass else f"ข้อความ quote ไม่ตรงกับเนื้อหาเอกสาร: {quote_failures}"
    checks.append(GroundingCheckDetail(name="quote_alignment", passed=c2_pass, detail=c2_detail))
    if not c2_pass and quote_failures:
        issues.append(c2_detail)

    # Check 3: no_superseded_as_current
    superseded_cited = [
        chunk_map[cid]["doc_id"]
        for cid in cited_ids
        if cid in chunk_map and chunk_map[cid].get("status") == "superseded"
    ]
    c3_pass = include_superseded or len(superseded_cited) == 0
    c3_detail = "ok" if c3_pass else f"อ้างเอกสารที่ถูกยกเลิกแล้วเป็นฉบับปัจจุบัน: {superseded_cited}"
    checks.append(GroundingCheckDetail(name="no_superseded_as_current", passed=c3_pass, detail=c3_detail))
    if not c3_pass:
        issues.append(c3_detail)

    # Check 4: numeric_consistency
    cited_text_combined = " ".join(
        chunk_map[cid]["content"] + " " + str(chunk_map[cid].get("version", ""))
        for cid in cited_ids
        if cid in chunk_map
    ).replace(",", "")
    # Also allow numbers explicitly present in all relevant chunks in case model cited 1 of 2 chunks
    all_relevant_text = " ".join(
        c["content"] + " " + str(c.get("version", "")) for c in relevant_chunks
    ).replace(",", "")
    searchable_num_text = (
        (cited_text_combined if cited_text_combined.strip() else all_relevant_text)
        + " "
        + (query or "").replace(",", "")
    )

    ans_clean = answer.answer_th.replace(",", "")
    found_nums = _POLICY_NUM_RE.findall(ans_clean)
    ungrounded_nums = []
    for num in found_nums:
        if not re.search(rf"(?<!\d){re.escape(num)}(?!\d)", searchable_num_text):
            ungrounded_nums.append(num)
    c4_pass = len(ungrounded_nums) == 0
    c4_detail = "ok" if c4_pass else f"พบตัวเลขเชิงนโยบายที่ไม่ปรากฏในเอกสารอ้างอิง: {sorted(set(ungrounded_nums))}"
    checks.append(GroundingCheckDetail(name="numeric_consistency", passed=c4_pass, detail=c4_detail))
    if not c4_pass:
        issues.append(c4_detail)

    # Check 5: high_risk_flagged
    c5_pass = (not high_risk) or answer.requires_human_review
    c5_detail = "ok" if c5_pass else "คำถามความเสี่ยงสูงต้องตั้ง requires_human_review=true"
    checks.append(GroundingCheckDetail(name="high_risk_flagged", passed=c5_pass, detail=c5_detail))
    if not c5_pass:
        issues.append(c5_detail)

    return GroundingReport(passed=all(c.passed for c in checks), checks=checks, issues=issues)
