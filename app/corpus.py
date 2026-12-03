"""Corpus loader and section-aware Thai Markdown chunker."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from langchain_core.documents import Document

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", flags=re.DOTALL)
_SECTION_RE = re.compile(r"(?=^##\s+)", flags=re.MULTILINE)


def parse_markdown_with_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_text(encoding="utf-8")
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {"doc_id": path.stem, "title": path.stem, "status": "active"}, raw
    meta = yaml.safe_load(m.group(1)) or {}
    body = m.group(2).strip()
    meta.setdefault("doc_id", path.stem)
    meta.setdefault("title", path.stem)
    meta.setdefault("status", "active")
    meta.setdefault("superseded_by", "")
    meta.setdefault("risk_level", "low")
    meta.setdefault("version", "1.0")
    meta.setdefault("synthetic", True)
    meta["source_file"] = path.name
    return meta, body


def load_corpus_documents(corpus_dir: Path | None = None) -> list[Document]:
    """Load all Markdown policy/law files and split by ## sections into LangChain Documents."""
    target_dir = corpus_dir or CORPUS_DIR
    docs: list[Document] = []
    for md_path in sorted(target_dir.glob("*.md")):
        meta, body = parse_markdown_with_frontmatter(md_path)
        parts = [p.strip() for p in _SECTION_RE.split(body) if p.strip()]
        section_idx = 0
        for part in parts:
            lines = part.splitlines()
            first_line = lines[0].strip() if lines else ""
            if not first_line.startswith("## "):
                # Skip top-level H1 / preamble if there are ## sections, unless no ## exists
                if any(p.startswith("## ") for p in parts):
                    continue
                section_title = meta["title"]
            else:
                section_title = first_line.lstrip("#").strip()

            section_idx += 1
            chunk_id = f"{meta['doc_id']}::S{section_idx}"
            chunk_meta = dict(meta)
            chunk_meta["chunk_id"] = chunk_id
            chunk_meta["section_title"] = section_title
            full_text = f"[{meta['title']} | {section_title}]\n{part}"
            docs.append(Document(page_content=full_text, metadata=chunk_meta))
    return docs


def list_corpus_catalog(corpus_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return document-level metadata summary for UI and inspection."""
    target_dir = corpus_dir or CORPUS_DIR
    items: list[dict[str, Any]] = []
    for md_path in sorted(target_dir.glob("*.md")):
        meta, _ = parse_markdown_with_frontmatter(md_path)
        items.append(meta)
    return items
