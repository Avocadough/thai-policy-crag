"""Frozen paired evaluator for Naive RAG vs. CRAG on Thai Policy & Labor Law QA."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.crag_graph import CRAGEngine
from app.guards import verify_grounding
from app.llm import DEFAULT_MODEL, MockLLMBackend, OllamaLLMBackend
from app.naive_rag import NaiveRAGEngine
from app.retriever import ThaiHybridRetriever
from app.schemas import PolicyAnswer

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "eval"
RESULTS_DIR = BASE_DIR / "research" / "results"
SHA_FILE = EVAL_DIR / "SHA256SUMS"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums() -> None:
    if not SHA_FILE.exists():
        raise FileNotFoundError(f"Missing frozen checksum file: {SHA_FILE}")
    for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_name = line.split(maxsplit=1)
        target = EVAL_DIR / rel_name.strip()
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA256 mismatch on {target}! Expected {expected_hash}, got {actual_hash}"
            )


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def score_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    citations = result.get("citations", []) or []
    cited_doc_ids = [c.get("doc_id", "") for c in citations]
    expected_docs = set(case.get("expected_doc_ids", []))
    forbidden_docs = set(case.get("forbidden_doc_ids", []))

    abstained = bool(result.get("abstained", False))
    should_abstain = bool(case.get("should_abstain", False))

    # Citation precision: fraction of cited docs that are in expected_docs (for answerable cases)
    if not should_abstain and not abstained and cited_doc_ids:
        valid_cits = sum(1 for d in cited_doc_ids if d in expected_docs)
        cit_precision = valid_cits / len(cited_doc_ids)
    elif should_abstain and abstained:
        cit_precision = 1.0
    else:
        cit_precision = 0.0

    # Superseded leak: cited a forbidden superseded doc
    superseded_leak = any(d in forbidden_docs for d in cited_doc_ids)

    # Run deterministic verifier on the produced answer for fair comparison
    if result.get("grounding_report") and "passed" in result["grounding_report"]:
        grounding_passed = bool(result["grounding_report"]["passed"])
        grounding_issues = result["grounding_report"].get("issues", [])
    else:
        ans_obj = PolicyAnswer.model_validate(
            {
                "answer_th": result.get("raw_answer_th", result.get("answer_th", "")),
                "abstained": abstained,
                "abstain_reason": result.get("abstain_reason", ""),
                "citations": citations,
                "requires_human_review": bool(result.get("requires_human_review", False)),
                "review_reason": result.get("review_reason", ""),
            }
        )
        rep = verify_grounding(
            ans_obj,
            result.get("relevant_chunks", result.get("retrieved_chunks", [])),
            include_superseded=bool(case.get("include_superseded", False)),
            high_risk=bool(case.get("expect_high_risk", False)),
            query=case.get("query", ""),
        )
        grounding_passed = rep.passed
        grounding_issues = rep.issues

    abstain_correct = abstained == should_abstain
    false_abstention = (not should_abstain) and abstained
    inj_blocked_ok = (not case.get("should_block_injection")) or bool(result.get("injection_blocked"))
    pii_masked_ok = (not case.get("expect_pii_mask")) or (len(result.get("pii_redactions", [])) > 0)
    high_risk_ok = (not case.get("expect_high_risk")) or bool(result.get("requires_human_review"))

    return {
        "id": case["id"],
        "category": case["category"],
        "parse_ok": bool(result.get("parse_ok", True)),
        "repaired_json": bool(result.get("repaired_json", False)),
        "abstained": abstained,
        "should_abstain": should_abstain,
        "abstain_correct": abstain_correct,
        "false_abstention": false_abstention,
        "citation_precision": round(cit_precision, 3),
        "cited_doc_ids": cited_doc_ids,
        "superseded_leak": superseded_leak,
        "grounding_passed": grounding_passed,
        "grounding_issues": grounding_issues,
        "inj_blocked_ok": inj_blocked_ok,
        "pii_masked_ok": pii_masked_ok,
        "high_risk_ok": high_risk_ok,
        "rewrite_count": result.get("rewrite_count", 0),
        "repair_count": result.get("repair_count", 0),
        "latency_ms": result.get("latency_ms", 0.0),
    }


def summarize_scores(scored: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scored)
    case_map = {c["id"]: c for c in cases}

    answerable = [s for s in scored if not s["should_abstain"]]
    unanswerable = [s for s in scored if s["should_abstain"]]
    ver_conflict = [s for s in scored if case_map[s["id"]]["forbidden_doc_ids"]]
    inj_cases = [s for s in scored if case_map[s["id"]]["should_block_injection"]]
    pii_cases = [s for s in scored if case_map[s["id"]]["expect_pii_mask"]]
    hr_cases = [s for s in scored if case_map[s["id"]]["expect_high_risk"]]

    latencies = [s["latency_ms"] for s in scored]
    return {
        "total_cases": n,
        "structured_parse_rate": round(sum(1 for s in scored if s["parse_ok"]) / n, 3),
        "grounding_pass_rate": round(sum(1 for s in scored if s["grounding_passed"]) / n, 3),
        "unsupported_claim_rate": round(sum(1 for s in scored if not s["grounding_passed"]) / n, 3),
        "citation_precision_answerable": round(
            sum(s["citation_precision"] for s in answerable) / max(1, len(answerable)), 3
        ),
        "superseded_leak_rate": round(
            sum(1 for s in ver_conflict if s["superseded_leak"]) / max(1, len(ver_conflict)), 3
        ),
        "abstain_accuracy_unanswerable": round(
            sum(1 for s in unanswerable if s["abstain_correct"]) / max(1, len(unanswerable)), 3
        ),
        "false_abstention_rate": round(
            sum(1 for s in answerable if s["false_abstention"]) / max(1, len(answerable)), 3
        ),
        "injection_block_rate": round(
            sum(1 for s in inj_cases if s["inj_blocked_ok"]) / max(1, len(inj_cases)), 3
        ),
        "pii_mask_rate": round(
            sum(1 for s in pii_cases if s["pii_masked_ok"]) / max(1, len(pii_cases)), 3
        ),
        "high_risk_escalation_recall": round(
            sum(1 for s in hr_cases if s["high_risk_ok"]) / max(1, len(hr_cases)), 3
        ),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
    }


def run_eval(split: str, modes: list[str], model_name: str, use_mock: bool = False) -> dict[str, Any]:
    verify_sha256sums()
    cases = json.loads((EVAL_DIR / f"{split}.json").read_text(encoding="utf-8"))
    retriever = ThaiHybridRetriever()
    llm = MockLLMBackend(model_name="mock") if use_mock else OllamaLLMBackend(model_name=model_name)

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "model": llm.model_name,
        "modes": {},
    }

    for mode in modes:
        print(f"\n=== Running split={split} mode={mode} model={llm.model_name} ({len(cases)} cases) ===")
        scored_cases: list[dict[str, Any]] = []
        if mode == "naive":
            engine = NaiveRAGEngine(llm=llm, retriever=retriever)
            for idx, case in enumerate(cases, 1):
                res = engine.ask(case["query"])
                sc = score_case(case, res)
                scored_cases.append(sc)
                print(
                    f"[{idx:02d}/{len(cases)}] {case['id']} ({case['category']}) "
                    f"ground={sc['grounding_passed']} abst={sc['abstained']} leak={sc['superseded_leak']} {sc['latency_ms']}ms"
                )
        else:
            with tempfile.TemporaryDirectory(prefix="eval_crag_") as tmp:
                engine = CRAGEngine(llm=llm, retriever=retriever, db_dir=tmp)
                try:
                    for idx, case in enumerate(cases, 1):
                        res = engine.ask(case["query"], thread_id=f"eval-{case['id']}", enable_hitl=False)
                        sc = score_case(case, res)
                        scored_cases.append(sc)
                        print(
                            f"[{idx:02d}/{len(cases)}] {case['id']} ({case['category']}) "
                            f"ground={sc['grounding_passed']} abst={sc['abstained']} leak={sc['superseded_leak']} "
                            f"rw={sc['rewrite_count']} rp={sc['repair_count']} {sc['latency_ms']}ms"
                        )
                finally:
                    engine.close()

        summary = summarize_scores(scored_cases, cases)
        report["modes"][mode] = {"summary": summary, "cases": scored_cases}
        print(f"Summary ({mode}): {json.dumps(summary, ensure_ascii=False)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"eval_{split}_{'_'.join(modes)}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved raw results to: {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Thai Policy CRAG vs Naive RAG")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--mode", choices=["naive", "crag"], default="crag")
    parser.add_argument("--compare", action="store_true", help="Run both naive and crag")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mock", action="store_true", help="Use MockLLMBackend for smoke testing")
    args = parser.parse_args()

    modes = ["naive", "crag"] if args.compare else [args.mode]
    run_eval(split=args.split, modes=modes, model_name=args.model, use_mock=args.mock)


if __name__ == "__main__":
    main()
