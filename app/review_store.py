"""Persistent SQLite queue for HR/Legal Human-in-the-Loop (HITL) review decisions."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ReviewNotFoundError(Exception):
    pass


class ReviewConflictError(Exception):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReviewStore:
    """Thread-safe SQLite store with BEGIN IMMEDIATE atomic decision transitions."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS review_queue (
                review_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                query TEXT NOT NULL,
                draft_answer TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                review_reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                reviewer_note TEXT NOT NULL DEFAULT '',
                final_answer TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                decided_at TEXT
            )
            """
        )

    def create_or_get_pending(
        self,
        review_id: str,
        thread_id: str,
        query: str,
        draft_answer: str,
        citations: list[dict[str, Any]],
        review_reason: str,
    ) -> dict[str, Any]:
        now = _utc_now()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT * FROM review_queue WHERE review_id = ?", (review_id,)
            ).fetchone()
            if row is None:
                self.conn.execute(
                    """
                    INSERT INTO review_queue (
                        review_id, thread_id, query, draft_answer, citations_json,
                        review_reason, status, reviewer_note, final_answer, created_at, decided_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'pending', '', '', ?, NULL)
                    """,
                    (
                        review_id,
                        thread_id,
                        query,
                        draft_answer,
                        json.dumps(citations, ensure_ascii=False),
                        review_reason,
                        now,
                    ),
                )
                row = self.conn.execute(
                    "SELECT * FROM review_queue WHERE review_id = ?", (review_id,)
                ).fetchone()
            self.conn.execute("COMMIT")
            return self._row_to_dict(row)
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def get_review(self, review_id: str) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT * FROM review_queue WHERE review_id = ?", (review_id,)
        ).fetchone()
        if row is None:
            raise ReviewNotFoundError(f"ไม่พบรายการตรวจสอบ {review_id}")
        return self._row_to_dict(row)

    def list_reviews(self, status: str | None = None) -> list[dict[str, Any]]:
        if status:
            rows = self.conn.execute(
                "SELECT * FROM review_queue WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM review_queue ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def decide_review(
        self,
        review_id: str,
        decision: str,
        reviewer_note: str = "",
        edited_answer: str | None = None,
    ) -> dict[str, Any]:
        if decision not in ("approved", "edited", "rejected"):
            raise ValueError(f"Invalid decision: {decision}")

        now = _utc_now()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT * FROM review_queue WHERE review_id = ?", (review_id,)
            ).fetchone()
            if row is None:
                self.conn.execute("ROLLBACK")
                raise ReviewNotFoundError(f"ไม่พบรายการตรวจสอบ {review_id}")
            if row["status"] != "pending":
                self.conn.execute("ROLLBACK")
                raise ReviewConflictError(
                    f"รายการ {review_id} ถูกตัดสินแล้วในสถานะ '{row['status']}'"
                )

            if decision == "approved":
                final_answer = row["draft_answer"]
            elif decision == "edited":
                final_answer = (edited_answer or "").strip() or row["draft_answer"]
            else:
                final_answer = (
                    "คำขอนี้ไม่ได้รับการอนุมัติจากฝ่าย HR/Legal ให้ตอบโดยอัตโนมัติ "
                    f"({reviewer_note or 'กรุณาติดต่อฝ่าย HR หรือฝ่ายกฎหมายโดยตรง'})"
                )

            self.conn.execute(
                """
                UPDATE review_queue
                SET status = ?, reviewer_note = ?, final_answer = ?, decided_at = ?
                WHERE review_id = ?
                """,
                (decision, reviewer_note, final_answer, now, review_id),
            )
            updated = self.conn.execute(
                "SELECT * FROM review_queue WHERE review_id = ?", (review_id,)
            ).fetchone()
            self.conn.execute("COMMIT")
            return self._row_to_dict(updated)
        except Exception:
            try:
                self.conn.execute("ROLLBACK")
            except sqlite3.OperationalError:
                pass
            raise

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "review_id": row["review_id"],
            "thread_id": row["thread_id"],
            "query": row["query"],
            "draft_answer": row["draft_answer"],
            "citations": json.loads(row["citations_json"]),
            "review_reason": row["review_reason"],
            "status": row["status"],
            "reviewer_note": row["reviewer_note"],
            "final_answer": row["final_answer"],
            "created_at": row["created_at"],
            "decided_at": row["decided_at"],
        }

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
