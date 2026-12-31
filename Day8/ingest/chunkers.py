"""Chunking strategies and consistent token-counting utilities for Day 8.

Token-counting method (used identically for BOTH strategies and all statistics):
- ``tiktoken`` with the ``cl100k_base`` encoding.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from typing import Any, Sequence

import tiktoken

TOKEN_ENCODING_NAME = "cl100k_base"
_ENCODER = tiktoken.get_encoding(TOKEN_ENCODING_NAME)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def encode_tokens(text: str) -> list[int]:
    """Encode text into ``cl100k_base`` token IDs."""
    return _ENCODER.encode(text, disallowed_special=())


def decode_tokens(tokens: Sequence[int]) -> str:
    """Decode ``cl100k_base`` token IDs back into text."""
    return _ENCODER.decode(list(tokens))


def count_tokens(text: str) -> int:
    """Count tokens using the repository-wide ``cl100k_base`` tokenizer."""
    if not text:
        return 0
    return len(encode_tokens(text))


def _group_records_by_source(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group parsed records by source filename while preserving input order."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        text = str(rec.get("extracted_text", "")).strip()
        if not text:
            continue
        source = str(rec.get("source", "unknown.pdf"))
        grouped[source].append(rec)
    return grouped


def _resolve_content_type(content_types: set[str]) -> str:
    """Summarize the content types present inside a chunk."""
    normalized = {"table" if ct in {"table", "table_raw"} else "text" for ct in content_types if ct}
    if not normalized:
        return "text"
    if len(normalized) == 1:
        return next(iter(normalized))
    return "mixed"


def chunk_fixed_size(
    records: Sequence[dict[str, Any]],
    *,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """Strategy A: Fixed-size sliding-window chunking across each document.

    Builds a continuous token stream per PDF so page boundaries do not drop or
    accidentally truncate content. Slides a window of ``chunk_size`` tokens with
    step ``chunk_size - overlap`` and attaches accurate source, page, and
    section metadata to every chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")

    stride = chunk_size - overlap
    chunks: list[dict[str, Any]] = []
    global_idx = 0

    for source, source_records in _group_records_by_source(records).items():
        source_url = str(source_records[0].get("source_url", ""))
        token_ids: list[int] = []
        # Record metadata span (start_tok, end_tok, page_number, section_heading, content_type)
        spans: list[tuple[int, int, int, str, str]] = []

        newline_tokens = encode_tokens("\n\n")
        for rec_idx, rec in enumerate(source_records):
            text = str(rec["extracted_text"]).strip()
            rec_tokens = encode_tokens(text)
            if not rec_tokens:
                continue

            start_pos = len(token_ids)
            if rec_idx > 0 and newline_tokens:
                token_ids.extend(newline_tokens)
                start_pos = len(token_ids)
            token_ids.extend(rec_tokens)
            end_pos = len(token_ids)

            spans.append(
                (
                    start_pos,
                    end_pos,
                    int(rec.get("page_number", 0)),
                    str(rec.get("section_heading", "Document Overview")),
                    str(rec.get("content_type", "text")),
                )
            )

        if not token_ids:
            continue

        span_cursor = 0
        start = 0
        while start < len(token_ids):
            end = min(start + chunk_size, len(token_ids))
            window_tokens = token_ids[start:end]
            chunk_text = decode_tokens(window_tokens).strip()

            while span_cursor < len(spans) and spans[span_cursor][1] <= start:
                span_cursor += 1

            pages: list[int] = []
            heading_votes: Counter[str] = Counter()
            content_types: set[str] = set()
            scan = span_cursor
            while scan < len(spans) and spans[scan][0] < end:
                s_start, s_end, pno, heading, ctype = spans[scan]
                overlap_len = max(0, min(end, s_end) - max(start, s_start))
                if overlap_len > 0:
                    pages.append(pno)
                    heading_votes[heading] += overlap_len
                    content_types.add(ctype)
                scan += 1

            unique_pages = sorted(set(pages))
            primary_page = unique_pages[0] if unique_pages else 0
            primary_heading = heading_votes.most_common(1)[0][0] if heading_votes else "Document Overview"

            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": f"fixed::{source}::{global_idx}",
                        "chunk_index": global_idx,
                        "strategy": "fixed",
                        "source": source,
                        "source_url": source_url,
                        "page_number": primary_page,
                        "page_numbers": unique_pages,
                        "section_heading": primary_heading,
                        "content_type": _resolve_content_type(content_types),
                        "token_count": len(window_tokens),
                        "text": chunk_text,
                    }
                )
                global_idx += 1

            if end >= len(token_ids):
                break
            start += stride

    return chunks


def _split_long_paragraph(text: str, max_tokens: int) -> list[str]:
    """Split an oversized paragraph by sentence boundaries (token fallback if needed)."""
    if count_tokens(text) <= max_tokens:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        toks = encode_tokens(text)
        return [decode_tokens(toks[i : i + max_tokens]).strip() for i in range(0, len(toks), max_tokens)]

    parts: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        sent_tokens = count_tokens(sentence)
        if sent_tokens > max_tokens:
            if current:
                parts.append(" ".join(current))
                current = []
                current_tokens = 0
            toks = encode_tokens(sentence)
            parts.extend(
                decode_tokens(toks[i : i + max_tokens]).strip()
                for i in range(0, len(toks), max_tokens)
            )
            continue

        if current and current_tokens + sent_tokens + 1 > max_tokens:
            parts.append(" ".join(current))
            current = [sentence]
            current_tokens = sent_tokens
        else:
            current.append(sentence)
            current_tokens += sent_tokens + (1 if len(current) > 1 else 0)

    if current:
        parts.append(" ".join(current))
    return [p for p in parts if p.strip()]


def _split_large_table(table_text: str, max_tokens: int) -> list[str]:
    """Split an oversized Markdown table by rows while repeating the header row."""
    if count_tokens(table_text) <= max_tokens:
        return [table_text]

    lines = [line for line in table_text.splitlines() if line.strip()]
    if len(lines) >= 3 and lines[0].startswith("|") and "---" in lines[1]:
        header_lines = lines[:2]
        header_block = "\n".join(header_lines)
        header_tokens = count_tokens(header_block)
        row_budget = max(50, max_tokens - header_tokens - 4)

        parts: list[str] = []
        current_rows: list[str] = []
        current_tokens = 0
        for row in lines[2:]:
            row_tokens = count_tokens(row)
            if current_rows and current_tokens + row_tokens + 1 > row_budget:
                parts.append("\n".join(header_lines + current_rows))
                current_rows = [row]
                current_tokens = row_tokens
            else:
                current_rows.append(row)
                current_tokens += row_tokens + 1
        if current_rows:
            parts.append("\n".join(header_lines + current_rows))
        return parts

    # Non-Markdown raw table fallback: split line by line.
    parts = []
    current_lines: list[str] = []
    current_tokens = 0
    for line in lines:
        ltok = count_tokens(line)
        if ltok > max_tokens:
            if current_lines:
                parts.append("\n".join(current_lines))
                current_lines = []
                current_tokens = 0
            toks = encode_tokens(line)
            parts.extend(decode_tokens(toks[i : i + max_tokens]).strip() for i in range(0, len(toks), max_tokens))
            continue
        if current_lines and current_tokens + ltok + 1 > max_tokens:
            parts.append("\n".join(current_lines))
            current_lines = [line]
            current_tokens = ltok
        else:
            current_lines.append(line)
            current_tokens += ltok + 1
    if current_lines:
        parts.append("\n".join(current_lines))
    return [p for p in parts if p.strip()]


def chunk_by_heading(
    records: Sequence[dict[str, Any]],
    *,
    max_tokens: int = 600,
) -> list[dict[str, Any]]:
    """Strategy B: Heading-based / logical section chunking.

    Groups consecutive paragraphs belonging to the same heading, keeps tables
    intact whenever they fit within ``max_tokens``, and splits oversized sections
    at paragraph/sentence boundaries (or row boundaries with repeated headers for
    oversized tables).
    """
    if max_tokens < 50:
        raise ValueError("max_tokens must be at least 50.")

    chunks: list[dict[str, Any]] = []
    global_idx = 0

    for source, source_records in _group_records_by_source(records).items():
        source_url = str(source_records[0].get("source_url", ""))

        # Build sequential logical sections whenever section_heading changes.
        sections: list[dict[str, Any]] = []
        for rec in source_records:
            heading = str(rec.get("section_heading", "Document Overview")).strip() or "Document Overview"
            if not sections or sections[-1]["heading"] != heading:
                sections.append({"heading": heading, "items": []})
            sections[-1]["items"].append(rec)

        for section in sections:
            heading = section["heading"]
            # Expand items into atomic blocks (keeping tables intact unless > max_tokens).
            blocks: list[dict[str, Any]] = []
            for item in section["items"]:
                text = str(item["extracted_text"]).strip()
                ctype = str(item.get("content_type", "text"))
                pno = int(item.get("page_number", 0))
                is_heading = bool(item.get("is_heading", False))

                if is_heading and len(section["items"]) > 1:
                    # Heading text will be included as context prefix below.
                    continue

                if ctype in {"table", "table_raw"}:
                    table_parts = _split_large_table(text, max_tokens=max_tokens)
                    for part in table_parts:
                        blocks.append({"text": part, "page_number": pno, "content_type": ctype})
                else:
                    para_parts = _split_long_paragraph(text, max_tokens=max_tokens)
                    for part in para_parts:
                        blocks.append({"text": part, "page_number": pno, "content_type": ctype})

            if not blocks:
                # Section contained only a heading line with no body text;
                # skip emitting a degenerate standalone heading chunk.
                continue

            # Reserve space for section heading context header when packing blocks.
            heading_prefix = f"Section: {heading}\n"
            prefix_tokens = count_tokens(heading_prefix)
            body_budget = max(40, max_tokens - prefix_tokens)

            current_texts: list[str] = []
            current_pages: list[int] = []
            current_ctypes: set[str] = set()
            current_tokens = 0

            def _flush() -> None:
                nonlocal global_idx, current_texts, current_pages, current_ctypes, current_tokens
                if not current_texts:
                    return
                body = "\n\n".join(current_texts).strip()
                if not body.lower().startswith(heading.lower()):
                    final_text = f"{heading_prefix}{body}".strip()
                else:
                    final_text = body
                unique_pages = sorted(set(current_pages))
                chunks.append(
                    {
                        "chunk_id": f"heading::{source}::{global_idx}",
                        "chunk_index": global_idx,
                        "strategy": "heading",
                        "source": source,
                        "source_url": source_url,
                        "page_number": unique_pages[0] if unique_pages else 0,
                        "page_numbers": unique_pages,
                        "section_heading": heading,
                        "content_type": _resolve_content_type(current_ctypes),
                        "token_count": count_tokens(final_text),
                        "text": final_text,
                    }
                )
                global_idx += 1
                current_texts = []
                current_pages = []
                current_ctypes = set()
                current_tokens = 0

            for blk in blocks:
                blk_tokens = count_tokens(blk["text"])
                is_table_blk = blk["content_type"] in {"table", "table_raw"}

                # Keep tables standalone when combining would push chunk past budget.
                if current_texts and current_tokens + blk_tokens + 2 > body_budget:
                    _flush()

                # Avoid mixing a large table with preceding prose if it crowds the chunk.
                if is_table_blk and current_texts and blk_tokens > body_budget * 0.6:
                    _flush()

                current_texts.append(blk["text"])
                current_pages.append(blk["page_number"])
                current_ctypes.add(blk["content_type"])
                current_tokens += blk_tokens + (2 if len(current_texts) > 1 else 0)

                if is_table_blk and blk_tokens >= body_budget * 0.7:
                    _flush()

            _flush()

    return chunks


def compute_chunk_stats(chunks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute consistent token-count statistics for a list of chunks."""
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_tokens": 0.0,
            "min_tokens": 0,
            "max_tokens": 0,
            "token_counter": f"tiktoken ({TOKEN_ENCODING_NAME})",
        }

    sizes = [int(c.get("token_count", count_tokens(str(c.get("text", ""))))) for c in chunks]
    return {
        "total_chunks": len(sizes),
        "avg_tokens": round(statistics.mean(sizes), 2),
        "min_tokens": min(sizes),
        "max_tokens": max(sizes),
        "token_counter": f"tiktoken ({TOKEN_ENCODING_NAME})",
    }
