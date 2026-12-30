"""Unit tests for the PyMuPDF parser (Day8/ingest/parser.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from Day8.ingest.parser import parse_pdf, parse_pdf_directory


def _create_sample_pdf(path: Path) -> Path:
    """Create a real multi-page PDF containing headings, body text, a table, and an empty page."""
    doc = fitz.open()

    # Page 1: Heading + body + running footer
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 72), "1. Equipment Maintenance Policy", fontsize=18, fontname="hebo")
    p1.insert_text(
        (50, 110),
        "Hospitals must perform scheduled preventive maintenance on all critical devices.",
        fontsize=11,
        fontname="helv",
    )
    p1.insert_text((50, 130), "All inspections are logged with device serial numbers.", fontsize=11, fontname="helv")
    p1.insert_text((50, 810), "Page 1 of 3", fontsize=9, fontname="helv")

    # Page 2: Intentionally blank page
    doc.new_page(width=595, height=842)

    # Page 3: New heading + simple bordered table
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 72), "2. Inspection Schedule", fontsize=18, fontname="hebo")

    # Draw a 3x3 bordered table grid
    x_cols = [50, 200, 350, 500]
    y_rows = [100, 130, 160, 190]
    shape = p3.new_shape()
    for y in y_rows:
        shape.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        shape.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()

    table_data = [
        ("Device", "Interval", "Owner"),
        ("Ventilator", "Quarterly", "Biomed Team"),
        ("Infusion Pump", "Annual", "Clinical Eng"),
    ]
    for r_idx, row in enumerate(table_data):
        for c_idx, cell in enumerate(row):
            p3.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 20), cell, fontsize=10, fontname="helv")

    p3.insert_text((50, 810), "Page 3 of 3", fontsize=9, fontname="helv")

    doc.save(path)
    doc.close()
    return path


def test_parse_pdf_extracts_text_headings_tables_and_metadata(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "sample_policy.pdf")
    records = parse_pdf(pdf_path, source_url="https://example.org/sample_policy.pdf")

    assert len(records) >= 3
    required_keys = {"source", "source_url", "page_number", "section_heading", "content_type", "extracted_text"}
    for rec in records:
        assert required_keys.issubset(rec.keys())
        assert rec["source"] == "sample_policy.pdf"
        assert rec["source_url"] == "https://example.org/sample_policy.pdf"

    # Page 2 is blank, so only pages 1 and 3 should appear (preserving original page numbers).
    pages_seen = sorted({r["page_number"] for r in records})
    assert pages_seen == [1, 3]

    # Running footer artifacts ("Page 1 of 3") must be stripped.
    full_text = "\n".join(r["extracted_text"] for r in records)
    assert "Page 1 of 3" not in full_text
    assert "preventive maintenance" in full_text

    # Headings detected properly.
    headings = {r["section_heading"] for r in records}
    assert "1. Equipment Maintenance Policy" in headings
    assert "2. Inspection Schedule" in headings

    # Table extracted (as Markdown table or preserved raw text fallback).
    table_records = [r for r in records if r["content_type"] in {"table", "table_raw"}]
    assert len(table_records) >= 1
    table_text = "\n".join(r["extracted_text"] for r in table_records)
    assert "Ventilator" in table_text
    assert "Quarterly" in table_text
    assert "Infusion Pump" in table_text


def test_parse_pdf_handles_empty_all_blank_pdf(tmp_path: Path) -> None:
    blank_pdf = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(blank_pdf)
    doc.close()

    records = parse_pdf(blank_pdf)
    assert records == []


def test_parse_pdf_raises_on_malformed_or_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_pdf(tmp_path / "does_not_exist.pdf")

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"NOT A VALID PDF FILE CONTENT")
    with pytest.raises(ValueError):
        parse_pdf(corrupt_pdf)


def test_parse_pdf_directory_summary(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_sample_pdf(pdf_dir / "doc_a.pdf")

    records, summary = parse_pdf_directory(pdf_dir)
    assert summary["pdf_count"] == 1
    assert summary["total_records"] == len(records)
    assert summary["files"][0]["source"] == "doc_a.pdf"
    assert summary["files"][0]["pages_with_content"] == 2
