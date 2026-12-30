"""PyMuPDF-based PDF parser preserving pages, sections, tables, and metadata.

Extracts text and tables page by page from real PDF documents while:
- stripping common running headers and footers,
- detecting headings using per-document font statistics (with PDF TOC fallback),
- formatting well-structured tables as Markdown tables,
- retaining poorly structured tables as readable raw text instead of dropping them,
- handling empty pages and malformed PDFs gracefully.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - fallback for older PyMuPDF installs
    import fitz

logger = logging.getLogger(__name__)

# Patterns for typical running headers, footers, and navigation artifacts.
_RUNNING_ARTIFACT_PATTERNS = (
    re.compile(r"^page\s+\d+(\s+of\s+\d+)?$", re.IGNORECASE),
    re.compile(r"^\d+\s*/\s*\d+$"),
    re.compile(r"^©\s*crown copyright\b", re.IGNORECASE),
    re.compile(r"^click for next page$", re.IGNORECASE),
    re.compile(r"^device decision$", re.IGNORECASE),
    re.compile(r"^index$", re.IGNORECASE),
    re.compile(r"^mhra$", re.IGNORECASE),
)

_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+){0,3}\.?\s+[A-Z]")
_BARE_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)*\.?$")
_TOC_DOTS_RE = re.compile(r"\.{4,}\s*\d+\s*$")


def load_source_urls(sources_path: Path | None) -> dict[str, str]:
    """Load a mapping from PDF filename to original source URL."""
    if sources_path is None or not sources_path.exists():
        return {}
    try:
        with sources_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read sources manifest %s: %s", sources_path, exc)
        return {}

    mapping: dict[str, str] = {}
    for entry in data.get("pdfs", []):
        filename = str(entry.get("filename", "")).strip()
        url = str(entry.get("source_url", "")).strip()
        if filename:
            mapping[filename] = url
    return mapping


def _clean_whitespace(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines/spaces."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def _is_running_artifact(line: str, repeated_lines: set[str]) -> bool:
    """Return True if a line is a repetitive header/footer or page number."""
    normalized = line.strip()
    if not normalized:
        return True
    if normalized in repeated_lines:
        return True
    return any(pattern.match(normalized) for pattern in _RUNNING_ARTIFACT_PATTERNS)


def _estimate_body_font_size(doc: Any) -> float:
    """Estimate the dominant body font size across the PDF.

    Excludes tiny annotation/footnote fonts (< 9pt) when standard-sized body
    text accounts for at least 40% of characters, avoiding Visio/diagram PDFs
    where dense 8pt labels skew the mode downward.
    """
    size_counts: Counter[float] = Counter()
    for page in doc:
        try:
            page_dict = page.get_text("dict")
        except Exception:
            continue
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if text:
                        size_counts[round(float(span.get("size", 0.0)), 1)] += len(text)
    if not size_counts:
        return 11.0

    total_chars = sum(size_counts.values())
    normal_counts = Counter({sz: cnt for sz, cnt in size_counts.items() if sz >= 9.0})
    if normal_counts and sum(normal_counts.values()) >= total_chars * 0.4:
        return float(normal_counts.most_common(1)[0][0])
    return float(size_counts.most_common(1)[0][0])


def _find_repeated_margin_lines(doc: Any) -> set[str]:
    """Identify identical lines appearing near page tops/bottoms on many pages."""
    if len(doc) < 4:
        return set()

    line_page_counts: Counter[str] = Counter()
    for page in doc:
        try:
            height = float(page.rect.height)
            blocks = page.get_text("blocks")
        except Exception:
            continue
        seen_on_page: set[str] = set()
        for blk in blocks:
            if len(blk) < 7 or blk[6] != 0:
                continue
            y0, y1, text = float(blk[1]), float(blk[3]), str(blk[4])
            if y0 <= height * 0.12 or y1 >= height * 0.88:
                for raw_line in text.splitlines():
                    line = re.sub(r"\s+", " ", raw_line).strip()
                    if line and len(line) <= 120:
                        seen_on_page.add(line)
        for line in seen_on_page:
            line_page_counts[line] += 1

    threshold = max(3, int(len(doc) * 0.35))
    return {line for line, count in line_page_counts.items() if count >= threshold}


def _build_toc_map(doc: Any) -> dict[int, str]:
    """Map 1-indexed page numbers to embedded PDF bookmark headings."""
    toc_map: dict[int, str] = {}
    try:
        toc = doc.get_toc()
    except Exception:
        return toc_map

    for entry in toc:
        if len(entry) >= 3:
            _level, title, page_num = entry[0], str(entry[1]).strip(), int(entry[2])
            if title and page_num > 0 and page_num not in toc_map:
                toc_map[page_num] = title
    return toc_map


def _is_heading_line(
    text: str,
    max_font_size: float,
    is_bold: bool,
    body_font_size: float,
) -> bool:
    """Heuristically classify whether a text line is a section heading."""
    cleaned = text.strip()
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 100:
        return False
    if _BARE_NUMBER_RE.match(cleaned):
        return False
    if _TOC_DOTS_RE.search(cleaned):
        return False
    if cleaned.startswith(("•", "-", "*", "–", "—", "(", "[")):
        return False
    if not cleaned[0].isupper() and not cleaned[0].isdigit():
        return False
    # Ignore full sentences ending in punctuation or containing colon-ended intros.
    if cleaned.endswith((".", ";", ",", ":")) and not _NUMBERED_HEADING_RE.match(cleaned):
        return False
    if ". " in cleaned and not _NUMBERED_HEADING_RE.match(cleaned):
        return False

    words = cleaned.split()
    # Strongly larger font than body text.
    if max_font_size >= body_font_size + 2.0 and len(words) <= 15:
        return True

    # Bold numbered heading (e.g., "2.1 Maintenance policy") or concise bold label.
    if is_bold and _NUMBERED_HEADING_RE.match(cleaned) and len(words) <= 14:
        return True
    if is_bold and max_font_size >= body_font_size - 0.1 and 1 <= len(words) <= 9:
        return True

    return False


def _bbox_overlap_ratio(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    """Fraction of ``inner`` rectangle area covered by ``outer`` rectangle."""
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _format_table_as_markdown(rows: list[list[str]]) -> str:
    """Format cleaned rows into a compact Markdown table string."""
    header = rows[0]
    separator = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in rows[1:]:
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def _extract_table_content(page: Any, table: Any) -> tuple[str, str, tuple[float, float, float, float]]:
    """Extract one detected PyMuPDF table as Markdown or readable raw text.

    Returns ``(content_type, extracted_text, bbox)`` where ``content_type`` is
    ``"table"`` for well-structured tables or ``"table_raw"`` when falling back
    to raw text for poorly structured tables.
    """
    bbox = tuple(float(v) for v in table.bbox)
    try:
        raw_rows = table.extract()
    except Exception as exc:
        logger.warning("Table extract() failed on page %d: %s", page.number + 1, exc)
        raw_rows = []

    # Clean cells and strip fully empty rows.
    cleaned_rows: list[list[str]] = []
    for row in raw_rows or []:
        if not row:
            continue
        cells = [re.sub(r"\s+", " ", str(cell)).strip() if cell is not None else "" for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if cleaned_rows:
        # Remove columns that are completely empty across all rows.
        max_cols = max(len(r) for r in cleaned_rows)
        non_empty_col_indices = [
            col_idx
            for col_idx in range(max_cols)
            if any(col_idx < len(r) and r[col_idx] for r in cleaned_rows)
        ]
        compact_rows = [
            [r[col_idx] if col_idx < len(r) else "" for col_idx in non_empty_col_indices]
            for r in cleaned_rows
        ]
        num_rows = len(compact_rows)
        num_cols = len(non_empty_col_indices)
        total_cells = num_rows * num_cols
        filled_cells = sum(1 for r in compact_rows for c in r if c)
        fill_ratio = filled_cells / total_cells if total_cells else 0.0

        # Well-structured table threshold: >=2 rows, >=2 cols, >=35% populated.
        if num_rows >= 2 and num_cols >= 2 and fill_ratio >= 0.35:
            return "table", _format_table_as_markdown(compact_rows), bbox

    # Fallback: keep poorly structured table content as readable raw text.
    try:
        clip_text = _clean_whitespace(page.get_text("text", clip=fitz.Rect(bbox)))
    except Exception:
        clip_text = ""

    if clip_text:
        return "table_raw", clip_text, bbox

    if cleaned_rows:
        flattened = "\n".join(" | ".join(c for c in r if c) for r in cleaned_rows)
        return "table_raw", flattened, bbox

    return "table_raw", "", bbox


def _extract_page_items(
    page: Any,
    *,
    body_font_size: float,
    repeated_lines: set[str],
    initial_heading: str,
) -> tuple[list[dict[str, Any]], str]:
    """Extract ordered text and table items from a single PyMuPDF page."""
    items: list[dict[str, Any]] = []
    current_heading = initial_heading
    table_bboxes: list[tuple[float, float, float, float]] = []

    # Step 1: Detect tables using PyMuPDF table detection.
    try:
        table_finder = page.find_tables()
        detected_tables = list(table_finder.tables) if table_finder and table_finder.tables else []
    except Exception as exc:
        logger.warning("find_tables() failed on page %d: %s", page.number + 1, exc)
        detected_tables = []

    for tbl in detected_tables:
        content_type, table_text, bbox = _extract_table_content(page, tbl)
        if table_text.strip():
            table_bboxes.append(bbox)
            items.append(
                {
                    "y0": bbox[1],
                    "x0": bbox[0],
                    "content_type": content_type,
                    "section_heading": current_heading,
                    "extracted_text": table_text.strip(),
                    "is_heading": False,
                }
            )

    # Step 2: Extract text blocks with font metadata, skipping table overlaps.
    try:
        page_dict = page.get_text("dict")
    except Exception as exc:
        logger.warning("get_text('dict') failed on page %d: %s", page.number + 1, exc)
        raw_text = _clean_whitespace(page.get_text("text")) if hasattr(page, "get_text") else ""
        if raw_text:
            items.append(
                {
                    "y0": 0.0,
                    "x0": 0.0,
                    "content_type": "text",
                    "section_heading": current_heading,
                    "extracted_text": raw_text,
                    "is_heading": False,
                }
            )
        return items, current_heading

    raw_blocks: list[dict[str, Any]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        bbox = tuple(float(v) for v in block.get("bbox", (0, 0, 0, 0)))
        if any(_bbox_overlap_ratio(bbox, tb) >= 0.5 for tb in table_bboxes):
            continue

        lines_info: list[tuple[str, float, bool]] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = "".join(str(span.get("text", "")) for span in spans).strip()
            line_text = re.sub(r"[ \t]+", " ", line_text)
            if not line_text or _is_running_artifact(line_text, repeated_lines):
                continue
            non_empty_spans = [s for s in spans if str(s.get("text", "")).strip()]
            max_sz = max((float(s.get("size", 0.0)) for s in non_empty_spans), default=0.0)
            is_bold = any(
                bool(int(s.get("flags", 0)) & 16) or "Bold" in str(s.get("font", ""))
                for s in non_empty_spans
            )
            lines_info.append((line_text, max_sz, is_bold))

        if not lines_info:
            continue
        raw_blocks.append({"y0": bbox[1], "x0": bbox[0], "lines": lines_info})

    # Merge text blocks and tables in vertical reading order, tracking headings.
    combined: list[dict[str, Any]] = []
    for blk in raw_blocks:
        combined.append({"kind": "text_block", **blk})
    for tbl_item in items:
        combined.append({"kind": "table_item", **tbl_item})
    combined.sort(key=lambda entry: (round(entry["y0"], 1), round(entry["x0"], 1)))

    ordered_records: list[dict[str, Any]] = []
    for entry in combined:
        if entry["kind"] == "table_item":
            entry["section_heading"] = current_heading
            ordered_records.append(entry)
            continue

        paragraph_lines: list[str] = []
        for line_text, max_sz, is_bold in entry["lines"]:
            if _is_heading_line(line_text, max_sz, is_bold, body_font_size):
                if paragraph_lines:
                    ordered_records.append(
                        {
                            "content_type": "text",
                            "section_heading": current_heading,
                            "extracted_text": "\n".join(paragraph_lines),
                            "is_heading": False,
                        }
                    )
                    paragraph_lines = []
                current_heading = line_text
                ordered_records.append(
                    {
                        "content_type": "text",
                        "section_heading": current_heading,
                        "extracted_text": line_text,
                        "is_heading": True,
                    }
                )
            else:
                paragraph_lines.append(line_text)

        if paragraph_lines:
            ordered_records.append(
                {
                    "content_type": "text",
                    "section_heading": current_heading,
                    "extracted_text": "\n".join(paragraph_lines),
                    "is_heading": False,
                }
            )

    return ordered_records, current_heading


def parse_pdf(pdf_path: Path | str, source_url: str = "") -> list[dict[str, Any]]:
    """Parse a single PDF into ordered records with full required metadata.

    Each returned dictionary contains:
    - ``source``: PDF filename
    - ``source_url``: original document URL
    - ``page_number``: 1-indexed page number
    - ``section_heading``: active heading/section label
    - ``content_type``: ``"text"``, ``"table"``, or ``"table_raw"``
    - ``extracted_text``: extracted readable text or Markdown table
    - ``is_heading``: boolean indicator used by heading-based chunking

    Raises ``FileNotFoundError`` if the file is missing and ``ValueError`` if
    the PDF is corrupted/malformed or cannot be opened by PyMuPDF.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise ValueError(f"Failed to open PDF {path.name!r}: {exc}") from exc

    records: list[dict[str, Any]] = []
    try:
        if len(doc) == 0:
            logger.warning("PDF %s has 0 pages.", path.name)
            return []

        body_font_size = _estimate_body_font_size(doc)
        repeated_lines = _find_repeated_margin_lines(doc)
        toc_map = _build_toc_map(doc)
        current_heading = "Document Overview"

        for page_idx in range(len(doc)):
            page_number = page_idx + 1
            if page_number in toc_map and current_heading == "Document Overview":
                current_heading = toc_map[page_number]
            elif page_number in toc_map and toc_map[page_number]:
                current_heading = toc_map[page_number]

            try:
                page = doc[page_idx]
                raw_check = page.get_text("text").strip()
            except Exception as exc:
                logger.warning("Error reading page %d of %s: %s", page_number, path.name, exc)
                continue

            if not raw_check:
                logger.info("Skipping empty page %d in %s.", page_number, path.name)
                continue

            page_items, current_heading = _extract_page_items(
                page,
                body_font_size=body_font_size,
                repeated_lines=repeated_lines,
                initial_heading=current_heading,
            )

            for item in page_items:
                text = item["extracted_text"].strip()
                if not text:
                    continue
                records.append(
                    {
                        "source": path.name,
                        "source_url": source_url,
                        "page_number": page_number,
                        "section_heading": item["section_heading"] or "Document Overview",
                        "content_type": item["content_type"],
                        "extracted_text": text,
                        "is_heading": bool(item.get("is_heading", False)),
                    }
                )
    finally:
        doc.close()

    return records


def parse_pdf_directory(
    pdf_dir: Path | str,
    sources_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse all PDF files inside ``pdf_dir`` and return records plus summary stats."""
    directory = Path(pdf_dir)
    if not directory.exists():
        raise FileNotFoundError(f"PDF directory not found: {directory}")

    url_map = load_source_urls(Path(sources_path) if sources_path else None)
    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {directory}")

    all_records: list[dict[str, Any]] = []
    per_file: list[dict[str, Any]] = []

    for pdf_path in pdf_files:
        source_url = url_map.get(pdf_path.name, "")
        records = parse_pdf(pdf_path, source_url=source_url)
        all_records.extend(records)

        pages_with_content = {r["page_number"] for r in records}
        table_count = sum(1 for r in records if r["content_type"] == "table")
        raw_table_count = sum(1 for r in records if r["content_type"] == "table_raw")
        heading_count = sum(1 for r in records if r.get("is_heading"))

        per_file.append(
            {
                "source": pdf_path.name,
                "source_url": source_url,
                "records": len(records),
                "pages_with_content": len(pages_with_content),
                "tables_markdown": table_count,
                "tables_raw_fallback": raw_table_count,
                "headings_detected": heading_count,
            }
        )

    summary = {
        "pdf_count": len(pdf_files),
        "total_records": len(all_records),
        "files": per_file,
        "median_records_per_pdf": statistics.median([f["records"] for f in per_file]) if per_file else 0,
    }
    return all_records, summary
