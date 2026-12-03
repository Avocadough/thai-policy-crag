"""Pydantic v2 structured schemas for the Thai Policy CRAG pipeline."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    intent: Literal["policy_qa", "law_qa", "comparison", "out_of_scope"] = "policy_qa"
    include_superseded: bool = False
    is_high_risk: bool = False
    risk_reason: str = ""
    sub_queries: list[str] = Field(default_factory=list, min_length=1, max_length=3)


class GradedChunk(BaseModel):
    chunk_id: str
    relevant: bool
    reason: str = ""


class BatchGradeResult(BaseModel):
    grades: list[GradedChunk] = Field(default_factory=list)


class RewriteResult(BaseModel):
    rewritten_queries: list[str] = Field(default_factory=list, min_length=1, max_length=3)
    rationale: str = ""


class CitationItem(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    version: str = ""
    status: str = "active"
    quote: str = ""


class PolicyAnswer(BaseModel):
    answer_th: str
    abstained: bool = False
    abstain_reason: str = ""
    citations: list[CitationItem] = Field(default_factory=list)
    requires_human_review: bool = False
    review_reason: str = ""


class GroundingCheckDetail(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class GroundingReport(BaseModel):
    passed: bool
    checks: list[GroundingCheckDetail] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class ReviewTicket(BaseModel):
    review_id: str
    thread_id: str
    query: str
    draft_answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    review_reason: str
    status: Literal["pending", "approved", "edited", "rejected"] = "pending"
    reviewer_note: str = ""
    final_answer: str = ""
    created_at: str
    decided_at: str | None = None
