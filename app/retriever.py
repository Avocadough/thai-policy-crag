"""Pure-Python Thai Hybrid Retriever (BM25 + char 3-gram + TF-IDF + RRF)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.documents import Document

from app.corpus import load_corpus_documents

# Domain lexicon for longest-match Thai sub-word tokenization (no external NLP deps)
THAI_DOMAIN_TERMS = sorted(
    [
        "ลาพักร้อน", "วันลาพักร้อน", "ลาป่วย", "ลากิจ", "ลาคลอด", "ใบรับรองแพทย์",
        "สะสมวันลา", "ข้ามปี", "ทดลองงาน", "อายุงาน", "ทำงานล่วงเวลา", "ค่าล่วงเวลา",
        "ทำงานจากที่บ้าน", "ไฮบริด", "ค่าจ้าง", "ค่าชดเชย", "เลิกจ้าง", "บอกกล่าวล่วงหน้า",
        "หนังสือเตือน", "พักงาน", "สอบสวน", "ลงโทษทางวินัย", "ทุจริต", "ละทิ้งหน้าที่",
        "ข้อมูลส่วนบุคคล", "ข้อมูลอ่อนไหว", "ความยินยอม", "ถอนความยินยอม", "เจ้าของข้อมูล",
        "ละเมิดข้อมูลส่วนบุคคล", "ข้อมูลรั่วไหล", "72 ชั่วโมง", "สคส", "ค่าปรับ",
        "ค่าอาหาร", "ค่าที่พัก", "ค่าเดินทาง", "เบิกค่าใช้จ่าย", "ใบเสร็จ", "แอลกอฮอล์",
        "รหัสผ่าน", "อุปกรณ์สูญหาย", "ซอร์สโค้ด", "คุ้มครองแรงงาน", "มาตรา 118",
        "มาตรา 119", "มาตรา 17", "มาตรา 30", "มาตรา 32", "มาตรา 34", "มาตรา 37",
        "มาตรา 41", "มาตรา 57", "มาตรา 59", "มาตรา 19", "มาตรา 24", "มาตรา 26",
        "HR Portal", "Core Hours", "Work from Home", "WFH", "OT", "PDPA", "DSAR",
        "DPO", "PDPC", "MFA", "VPN", "GenAI", "Finance Director", "HR Director", "Legal",
    ],
    key=len,
    reverse=True,
)

_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:\.[0-9]+)?|[ก-๙]+")


def tokenize_thai_hybrid(text: str) -> list[str]:
    """Tokenize Thai+English text into domain words + Thai 3-grams for robust matching."""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []

    # 1. Extract domain compound terms explicitly
    for term in THAI_DOMAIN_TERMS:
        t_low = term.lower()
        if t_low in lowered:
            tokens.append(t_low)

    # 2. Extract word/number spans and Thai 3-grams
    for span in _WORD_RE.findall(lowered):
        tokens.append(span)
        if re.match(r"^[ก-๙]+$", span) and len(span) >= 3:
            for i in range(len(span) - 2):
                tokens.append(span[i : i + 3])
    return tokens


class ThaiHybridRetriever:
    """In-memory hybrid BM25 + TF-IDF cosine retriever with Reciprocal Rank Fusion."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        self.documents = documents if documents is not None else load_corpus_documents()
        self.doc_tokens: list[list[str]] = [tokenize_thai_hybrid(d.page_content) for d in self.documents]
        self.doc_tf: list[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens: list[int] = [len(toks) for toks in self.doc_tokens]
        self.avg_dl: float = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0

        n_docs = len(self.documents)
        df: Counter[str] = Counter()
        for tf in self.doc_tf:
            for term in tf:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        self.tfidf_idf: dict[str, float] = {
            term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for term, freq in df.items()
        }

        self.doc_tfidf_vecs: list[dict[str, float]] = []
        self.doc_tfidf_norms: list[float] = []
        for tf in self.doc_tf:
            vec = {term: (1.0 + math.log(cnt)) * self.tfidf_idf.get(term, 1.0) for term, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_tfidf_vecs.append(vec)
            self.doc_tfidf_norms.append(norm)

    def _bm25_scores(self, q_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores: list[float] = []
        q_unique = set(q_tokens)
        for idx, tf in enumerate(self.doc_tf):
            dl = self.doc_lens[idx] or 1
            score = 0.0
            for term in q_unique:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + k1 * (1.0 - b + b * (dl / self.avg_dl))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            scores.append(score)
        return scores

    def _tfidf_cosine_scores(self, q_tokens: list[str]) -> list[float]:
        q_tf = Counter(q_tokens)
        q_vec = {term: (1.0 + math.log(cnt)) * self.tfidf_idf.get(term, 1.0) for term, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores: list[float] = []
        for d_vec, d_norm in zip(self.doc_tfidf_vecs, self.doc_tfidf_norms):
            dot = sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            scores.append(dot / (q_norm * d_norm))
        return scores

    def _rank_indices(self, scores: list[float], allowed_indices: list[int]) -> dict[int, int]:
        sorted_idx = sorted(allowed_indices, key=lambda i: scores[i], reverse=True)
        return {doc_idx: rank + 1 for rank, doc_idx in enumerate(sorted_idx)}

    def retrieve(
        self,
        query: str,
        k: int = 5,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks with RRF fusion and active-version filtering."""
        q_tokens = tokenize_thai_hybrid(query)
        allowed = [
            idx
            for idx, doc in enumerate(self.documents)
            if include_superseded or doc.metadata.get("status", "active") != "superseded"
        ]
        if not allowed:
            return []

        bm25 = self._bm25_scores(q_tokens)
        tfidf = self._tfidf_cosine_scores(q_tokens)
        r_bm25 = self._rank_indices(bm25, allowed)
        r_tfidf = self._rank_indices(tfidf, allowed)

        rrf_k = 60.0
        fused: list[tuple[int, float]] = []
        for idx in allowed:
            rrf_score = (1.0 / (rrf_k + r_bm25[idx])) + (1.0 / (rrf_k + r_tfidf[idx]))
            # Mild tie-breaker boost for active documents when include_superseded=True
            if self.documents[idx].metadata.get("status") == "active":
                rrf_score += 0.0005
            fused.append((idx, rrf_score))

        fused.sort(key=lambda pair: pair[1], reverse=True)
        results: list[dict[str, Any]] = []
        for idx, score in fused[:k]:
            doc = self.documents[idx]
            results.append(
                {
                    "chunk_id": doc.metadata["chunk_id"],
                    "doc_id": doc.metadata["doc_id"],
                    "title": doc.metadata["title"],
                    "category": doc.metadata.get("category", ""),
                    "version": str(doc.metadata.get("version", "")),
                    "effective_date": str(doc.metadata.get("effective_date", "")),
                    "status": doc.metadata.get("status", "active"),
                    "superseded_by": doc.metadata.get("superseded_by", ""),
                    "risk_level": doc.metadata.get("risk_level", "low"),
                    "section_title": doc.metadata.get("section_title", ""),
                    "content": doc.page_content,
                    "score": round(score, 6),
                }
            )
        return results

    def naive_retrieve(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        """Naive baseline retriever: plain BM25 WITHOUT superseded-version filtering."""
        q_tokens = tokenize_thai_hybrid(query)
        bm25 = self._bm25_scores(q_tokens)
        ranked = sorted(range(len(self.documents)), key=lambda i: bm25[i], reverse=True)[:k]
        results: list[dict[str, Any]] = []
        for idx in ranked:
            doc = self.documents[idx]
            results.append(
                {
                    "chunk_id": doc.metadata["chunk_id"],
                    "doc_id": doc.metadata["doc_id"],
                    "title": doc.metadata["title"],
                    "category": doc.metadata.get("category", ""),
                    "version": str(doc.metadata.get("version", "")),
                    "effective_date": str(doc.metadata.get("effective_date", "")),
                    "status": doc.metadata.get("status", "active"),
                    "superseded_by": doc.metadata.get("superseded_by", ""),
                    "risk_level": doc.metadata.get("risk_level", "low"),
                    "section_title": doc.metadata.get("section_title", ""),
                    "content": doc.page_content,
                    "score": round(bm25[idx], 6),
                }
            )
        return results
