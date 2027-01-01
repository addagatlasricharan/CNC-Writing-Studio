import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.document_processor.txt_parser import TxtParser
from app.document_processor.docx_parser import DocxParser
from app.document_processor.pdf_parser import PdfParser
from app.document_processor.image_parser import ImageParser
from app.document_processor.engine import DocumentProcessingEngine
from app.models.document_schemas import (
    IntermediateDocument,
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    ListElement,
    TableElement,
    ImageElement,
    DiagramElement,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
client = TestClient(app)

# ============================================================================
# 1. TXT REGRESSION TESTS
# ============================================================================

def test_txt_main_title_detection():
    parser = TxtParser()
    pages = parser.parse_file(FIXTURES_DIR / "sample.txt")
    assert len(pages) == 1
    page = pages[0]

    # First element should be detected as the Main Title (H1)
    first_elem = page.elements[0]
    assert first_elem.type == "heading"
    assert first_elem.level == 1
    assert "CNC Handwriting Studio Specification" in first_elem.content

def test_txt_numbered_section_headings():
    parser = TxtParser()
    pages = parser.parse_file(FIXTURES_DIR / "sample.txt")
    headings = [e for e in pages[0].elements if e.type == "heading"]
    heading_texts = [h.content for h in headings]

    # Section headings like '1. PROJECT OVERVIEW' must be classified as headings, not lists
    assert any("1. PROJECT OVERVIEW" in h for h in heading_texts)
    assert any("2. EXECUTION WORKFLOW" in h for h in heading_texts)

def test_txt_decimal_subheadings():
    parser = TxtParser()
    pages = parser.parse_file(FIXTURES_DIR / "sample.txt")
    headings = [e for e in pages[0].elements if e.type == "heading"]
    heading_texts = [h.content for h in headings]

    # Subheadings like 1.1 and 1.1.1 must be recognized as headings with proper levels
    sub_1_1 = next((h for h in headings if "1.1 Supported Inputs" in h.content), None)
    assert sub_1_1 is not None
    assert sub_1_1.level == 2

    sub_1_1_1 = next((h for h in headings if "1.1.1 Format Details" in h.content), None)
    assert sub_1_1_1 is not None
    assert sub_1_1_1.level == 3

def test_txt_actual_numbered_lists():
    parser = TxtParser()
    pages = parser.parse_file(FIXTURES_DIR / "sample.txt")
    lists = [e for e in pages[0].elements if e.type == "list"]
    numbered_lists = [l for l in lists if l.list_type == "numbered"]

    # Numbered execution steps must be classified as an actual numbered list
    assert len(numbered_lists) >= 1
    items = numbered_lists[0].items
    assert len(items) == 3
    assert "Parse raw structure" in items[0]
    assert "Review and correct" in items[1]
    assert "Generate smooth" in items[2]

def test_txt_bullet_lists():
    parser = TxtParser()
    pages = parser.parse_file(FIXTURES_DIR / "sample.txt")
    lists = [e for e in pages[0].elements if e.type == "list"]
    bullet_lists = [l for l in lists if l.list_type == "bullet"]

    assert len(bullet_lists) >= 1
    items = bullet_lists[0].items
    assert len(items) == 4
    assert any("PDF extraction" in it for it in items)
    assert any("Word DOCX" in it for it in items)
    assert any("Plain text" in it for it in items)
    assert any("image OCR" in it for it in items)

def test_txt_paragraph_wrapping_and_boundaries():
    parser = TxtParser()
    pages = parser.parse_file(FIXTURES_DIR / "sample.txt")
    paras = [e for e in pages[0].elements if e.type == "paragraph"]

    # Consecutive lines under 1. PROJECT OVERVIEW should be combined into a single paragraph
    assert len(paras) >= 1
    combined_para = next(
        (p for p in paras if "Physical paper dimensions" in p.content and "strictly enforced" in p.content), None
    )
    assert combined_para is not None

def test_txt_unicode_preservation():
    parser = TxtParser()
    pages = parser.parse_file(FIXTURES_DIR / "sample.txt")
    all_text = " ".join([getattr(e, "content", "") for e in pages[0].elements])

    # Must preserve currency, math, and unicode symbols without replacement
    required_symbols = ["₹", "€", "£", "©", "®", "™", "±", "≤", "≥", "→", "✓"]
    for sym in required_symbols:
        assert sym in all_text, f"Symbol {sym} was lost or corrupted during TXT parsing."


# ============================================================================
# 2. DOCX REGRESSION TESTS
# ============================================================================

def test_docx_h1_h6_heading_detection(tmp_path):
    parser = DocxParser()
    pages = parser.parse(FIXTURES_DIR / "sample.docx", tmp_path / "assets")
    headings = [e for e in pages[0].elements if e.type == "heading"]

    levels = {h.level for h in headings}
    assert 1 in levels  # H1
    assert 2 in levels  # H2
    assert 3 in levels  # H3

    h1 = next(h for h in headings if h.level == 1)
    assert "Architecture" in h1.content

def test_docx_separate_paragraphs(tmp_path):
    parser = DocxParser()
    pages = parser.parse(FIXTURES_DIR / "sample.docx", tmp_path / "assets")
    paras = [e for e in pages[0].elements if e.type == "paragraph"]

    assert len(paras) >= 1
    assert "validates Word extraction" in paras[0].content

def test_docx_run_level_formatting(tmp_path):
    parser = DocxParser()
    pages = parser.parse(FIXTURES_DIR / "sample.docx", tmp_path / "assets")
    paras = [e for e in pages[0].elements if e.type == "paragraph"]
    para = paras[0]

    # Verify run-level decomposition
    assert para.runs is not None
    assert len(para.runs) >= 4

    # Run with bold
    bold_run = next((r for r in para.runs if "bold text" in r.text), None)
    assert bold_run is not None
    assert bold_run.formatting.bold is True
    assert bold_run.formatting.font_name == "Calibri"
    assert bold_run.formatting.font_size_pt == 11.0

    # Run with italic
    italic_run = next((r for r in para.runs if "italicized terms" in r.text), None)
    assert italic_run is not None
    assert italic_run.formatting.italic is True

    # Run with underline
    under_run = next((r for r in para.runs if "underlined" in r.text), None)
    assert under_run is not None
    assert under_run.formatting.underline is True

def test_docx_font_properties_and_colors(tmp_path):
    parser = DocxParser()
    pages = parser.parse(FIXTURES_DIR / "sample.docx", tmp_path / "assets")
    para = [e for e in pages[0].elements if e.type == "paragraph"][0]

    # Check font color RGB (#0066CC)
    colored_run = next((r for r in para.runs if "italicized" in r.text), None)
    assert colored_run is not None
    assert colored_run.formatting.color == "#0066CC"

def test_docx_superscript_subscript_highlight(tmp_path):
    parser = DocxParser()
    pages = parser.parse(FIXTURES_DIR / "sample.docx", tmp_path / "assets")
    para = [e for e in pages[0].elements if e.type == "paragraph"][0]

    super_run = next((r for r in para.runs if "superscript" in r.text), None)
    assert super_run is not None
    assert super_run.formatting.superscript is True

    sub_run = next((r for r in para.runs if "subscript" in r.text), None)
    assert sub_run is not None
    assert sub_run.formatting.subscript is True

    highlight_run = next((r for r in para.runs if "highlighted" in r.text), None)
    assert highlight_run is not None
    assert highlight_run.formatting.highlight is not None
    assert "YELLOW" in highlight_run.formatting.highlight.upper()

def test_docx_bullet_and_numbered_lists(tmp_path):
    parser = DocxParser()
    pages = parser.parse(FIXTURES_DIR / "sample.docx", tmp_path / "assets")
    lists = [e for e in pages[0].elements if e.type == "list"]

    # Verify bullet list
    bullet_list = next((l for l in lists if l.list_type == "bullet"), None)
    assert bullet_list is not None
    assert len(bullet_list.items) == 3
    assert any("CoreXY Gantry" in it for it in bullet_list.items)

    # Verify numbered list
    num_list = next((l for l in lists if l.list_type == "numbered"), None)
    assert num_list is not None
    assert len(num_list.items) == 3
    assert any("Power on" in it for it in num_list.items)

def test_docx_structured_tables(tmp_path):
    parser = DocxParser()
    pages = parser.parse(FIXTURES_DIR / "sample.docx", tmp_path / "assets")
    tables = [e for e in pages[0].elements if e.type == "table"]

    assert len(tables) == 1
    assert tables[0].headers == ["Axis", "Travel (mm)", "Max Speed (mm/min)"]
    assert len(tables[0].rows) == 3
    assert tables[0].rows[0] == ["X Axis", "300.0", "4000"]


# ============================================================================
# 3. PDF REGRESSION TESTS
# ============================================================================

def test_pdf_multi_column_reading_order(tmp_path):
    parser = PdfParser()
    pages = parser.parse(FIXTURES_DIR / "multi_column.pdf", tmp_path / "assets")
    assert len(pages) == 1

    # Extract all text blocks in order
    all_content = [getattr(e, "content", "") for e in pages[0].elements if hasattr(e, "content")]

    # Left column block 1 must appear before Left column block 2
    # AND Left column block 2 must appear BEFORE Right column block 1!
    idx_left_1 = next(i for i, c in enumerate(all_content) if "Left Column Block 1" in c)
    idx_left_2 = next(i for i, c in enumerate(all_content) if "Left Column Block 2" in c)
    idx_right_1 = next(i for i, c in enumerate(all_content) if "Right Column Block 1" in c)
    idx_right_2 = next(i for i, c in enumerate(all_content) if "Right Column Block 2" in c)

    assert idx_left_1 < idx_left_2, "Left column blocks are out of order"
    assert idx_left_2 < idx_right_1, "Left column block 2 should be read before Right column block 1 (interleaving defect)"
    assert idx_right_1 < idx_right_2, "Right column blocks are out of order"

def test_pdf_headings_and_paragraphs(tmp_path):
    parser = PdfParser()
    pages = parser.parse(FIXTURES_DIR / "sample.pdf", tmp_path / "assets")
    elem_types = [e.type for e in pages[0].elements]

    assert "heading" in elem_types
    assert "paragraph" in elem_types

def test_pdf_lists(tmp_path):
    parser = PdfParser()
    pages = parser.parse(FIXTURES_DIR / "sample.pdf", tmp_path / "assets")
    lists = [e for e in pages[0].elements if e.type == "list"]

    assert len(lists) >= 1
    assert lists[0].list_type == "bullet"
    assert len(lists[0].items) >= 2
    assert any("vector stroke generation" in it for it in lists[0].items)

def test_pdf_table_and_cell_deduplication(tmp_path):
    parser = PdfParser()
    pages = parser.parse(FIXTURES_DIR / "sample.pdf", tmp_path / "assets")

    # Table must be extracted
    tables = [e for e in pages[0].elements if e.type == "table"]
    assert len(tables) >= 1
    headers = tables[0].headers
    assert any("Module" in h for h in headers)
    assert any("Status" in h for h in headers)

    # Table cells (Module, Status, Document Parser, Active, Unit Tested) must NOT be duplicated as separate paragraphs
    paras = [e for e in pages[0].elements if e.type == "paragraph"]
    para_contents = [p.content for p in paras]
    for pc in para_contents:
        assert pc != "Module Status Verification", "Table headers extracted redundantly as paragraph"
        assert pc != "Document Parser Active Unit Tested", "Table cells extracted redundantly as paragraph"

def test_pdf_table_continuation_across_pages(tmp_path):
    parser = PdfParser()
    pages = parser.parse(FIXTURES_DIR / "multi_page_table.pdf", tmp_path / "assets")
    assert len(pages) == 2

    p1_tables = [e for e in pages[0].elements if e.type == "table"]
    p2_tables = [e for e in pages[1].elements if e.type == "table"]

    assert len(p1_tables) == 1
    assert len(p2_tables) == 1

    t1 = p1_tables[0]
    t2 = p2_tables[0]

    # Verify continuation link flags
    assert t1.continues_on_next_page is True, "Page 1 table should indicate continuation"
    assert t2.continued_from_previous_page is True, "Page 2 table should indicate continuation from previous page"
    assert t1.table_id == t2.table_id, "Continuation tables must share the same table_id"

def test_pdf_unicode_and_special_characters(tmp_path):
    parser = PdfParser()
    pages = parser.parse(FIXTURES_DIR / "sample.pdf", tmp_path / "assets")
    all_text = " ".join([getattr(e, "content", "") for e in pages[0].elements if hasattr(e, "content")])

    # Special characters in PDF must be preserved
    required = ["₹", "€", "±", "≤", "≥", "→"]
    for sym in required:
        assert sym in all_text, f"PDF parser dropped symbol: {sym}"

def test_pdf_scanned_ocr_detection(tmp_path):
    parser = PdfParser()
    pages = parser.parse(FIXTURES_DIR / "scanned_page.pdf", tmp_path / "assets", ocr_mode="auto")
    assert len(pages) == 1
    page = pages[0]

    assert page.has_scanned_content is True
    # Must have extracted OCR text
    text_elems = [e for e in page.elements if e.type in ["heading", "paragraph"]]
    assert len(text_elems) >= 2

    # Check OCR confidence is present on extracted elements
    confidences = [getattr(e, "ocr_confidence") for e in text_elems if getattr(e, "ocr_confidence", None) is not None]
    assert len(confidences) > 0
    assert all(c > 0.5 for c in confidences)


# ============================================================================
# 4. IMAGE PROCESSING & OCR REGRESSION TESTS
# ============================================================================

def test_image_text_only_ocr(tmp_path):
    parser = ImageParser()
    pages = parser.parse(FIXTURES_DIR / "sample_text_only.png", tmp_path / "assets")
    assert len(pages) == 1
    page = pages[0]

    text_elems = [e for e in page.elements if e.type in ["heading", "paragraph"]]
    diagram_elems = [e for e in page.elements if e.type == "diagram"]

    # Text must be extracted
    assert len(text_elems) >= 3
    # Pure text image should NOT create false diagram elements
    assert len(diagram_elems) == 0

    all_content = " ".join([e.content for e in text_elems])
    assert "CLEAN" in all_content or "DOCUMENT" in all_content or "single" in all_content.lower()

def test_image_diagram_only_preservation(tmp_path):
    parser = ImageParser()
    pages = parser.parse(FIXTURES_DIR / "sample_diagram_only.png", tmp_path / "assets")
    assert len(pages) == 1
    page = pages[0]

    # Diagram must be preserved as graphic object
    diagrams = [e for e in page.elements if e.type == "diagram"]
    assert len(diagrams) == 1
    assert diagrams[0].width_mm > 0
    assert diagrams[0].height_mm > 0
    assert diagrams[0].bbox is not None

def test_image_mixed_content_ocr_and_diagram(tmp_path):
    parser = ImageParser()
    pages = parser.parse(FIXTURES_DIR / "sample_scanned.png", tmp_path / "assets")
    assert len(pages) == 1
    page = pages[0]

    # Critical requirement: Both text lines AND the diagram must be preserved!
    diagrams = [e for e in page.elements if e.type == "diagram"]
    assert len(diagrams) == 1, "Failed to preserve technical schematic diagram in mixed image"

    text_elems = [e for e in page.elements if e.type in ["heading", "paragraph"]]
    assert len(text_elems) >= 3, "Failed to extract text lines via OCR in mixed image"

    all_content = " ".join([e.content for e in text_elems])
    assert "DOCUMENT SCAN SAMPLE" in all_content or "DOCUMENTSCANSAMPLE" in all_content or "High-resolution OCR" in all_content

def test_image_ocr_confidence_and_bboxes(tmp_path):
    parser = ImageParser()
    pages = parser.parse(FIXTURES_DIR / "sample_scanned.png", tmp_path / "assets")
    text_elems = [e for e in pages[0].elements if e.type in ["heading", "paragraph"]]

    for elem in text_elems:
        assert elem.ocr_confidence is not None
        assert 0.0 <= elem.ocr_confidence <= 1.0
        assert elem.bbox is not None
        assert len(elem.bbox) == 4
        assert elem.ocr_corrected is False

def test_image_ocr_status_consistency():
    engine = DocumentProcessingEngine()
    
    # 1. Mixed image with text: status must be 'ready' with nonzero words/chars
    with open(FIXTURES_DIR / "sample_scanned.png", "rb") as f:
        meta_mixed = engine.handle_upload("sample_scanned.png", f.read())
    int_mixed = engine.extract(meta_mixed.document_id)
    assert int_mixed.metadata.ocr_applied is True
    assert int_mixed.metadata.ocr_needed is False
    assert int_mixed.metadata.total_words > 0
    assert int_mixed.metadata.total_characters > 0
    assert int_mixed.metadata.status == "ready"

    # 2. Diagram-only image with 0 text: status must be 'warning' with explanatory message
    with open(FIXTURES_DIR / "sample_diagram_only.png", "rb") as f:
        meta_diag = engine.handle_upload("sample_diagram_only.png", f.read())
    int_diag = engine.extract(meta_diag.document_id)
    assert int_diag.metadata.ocr_applied is True
    assert int_diag.metadata.total_words == 0
    assert int_diag.metadata.status == "warning"
    assert int_diag.metadata.warning_message is not None


# ============================================================================
# 5. API INTEGRATION & LIFECYCLE TESTS
# ============================================================================

def test_api_v1_full_lifecycle_crud():
    # 1. Upload TXT file
    with open(FIXTURES_DIR / "sample.txt", "rb") as f:
        upload_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("sample.txt", f, "text/plain")},
        )
    assert upload_resp.status_code == 200
    upload_data = upload_resp.json()
    doc_id = upload_data["document_id"]
    assert doc_id.startswith("DOC_")

    # 2. GET /api/v1/documents/{id}
    meta_resp = client.get(f"/api/v1/documents/{doc_id}")
    assert meta_resp.status_code == 200
    assert meta_resp.json()["document_id"] == doc_id

    # 3. POST /api/v1/documents/{id}/extract
    extract_resp = client.post(
        f"/api/v1/documents/{doc_id}/extract",
        json={"ocr_mode": "auto", "preserve_images": True},
    )
    assert extract_resp.status_code == 200
    int_doc = extract_resp.json()
    assert int_doc["document_id"] == doc_id
    assert len(int_doc["pages"]) > 0

    # 4. GET /api/v1/documents/{id}/content
    content_resp = client.get(f"/api/v1/documents/{doc_id}/content")
    assert content_resp.status_code == 200
    assert content_resp.json()["metadata"]["status"] == "ready"

    # 5. PUT /api/v1/documents/{id}/content (User OCR / Content Correction)
    current_pages = int_doc["pages"]
    current_pages[0]["elements"][0]["content"] = "CORRECTED HEADING TITLE"
    current_pages[0]["elements"][0]["ocr_corrected"] = True

    update_resp = client.put(
        f"/api/v1/documents/{doc_id}/content",
        json={"pages": current_pages},
    )
    assert update_resp.status_code == 200
    updated_doc = update_resp.json()
    assert updated_doc["pages"][0]["elements"][0]["content"] == "CORRECTED HEADING TITLE"
    assert updated_doc["pages"][0]["elements"][0]["ocr_corrected"] is True

    # 6. DELETE /api/v1/documents/{id}
    del_resp = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"

    # Verify deleted
    get_after_del = client.get(f"/api/v1/documents/{doc_id}")
    assert get_after_del.status_code == 404

def test_api_v1_load_samples():
    for sample_name in ["pdf", "docx", "txt", "image"]:
        resp = client.post(f"/api/v1/documents/load-sample/{sample_name}")
        assert resp.status_code == 200, f"Failed to load sample: {sample_name}"
        data = resp.json()
        assert len(data["pages"]) > 0
        assert data["metadata"]["total_words"] > 0
        # Clean up
        client.delete(f"/api/v1/documents/{data['document_id']}")

def test_api_v1_pasted_text_upload():
    upload_resp = client.post(
        "/api/v1/documents/upload",
        data={"pasted_text": "Pasted notes for CNC plot.\nLine two.", "title": "QuickNote"},
    )
    assert upload_resp.status_code == 200
    doc_id = upload_resp.json()["document_id"]

    # Extract
    extract_resp = client.post(f"/api/v1/documents/{doc_id}/extract")
    assert extract_resp.status_code == 200
    int_doc = extract_resp.json()
    assert int_doc["source_type"] == "pasted"
    assert len(int_doc["pages"][0]["elements"]) >= 1

    # Clean up
    client.delete(f"/api/v1/documents/{doc_id}")


# ============================================================================
# 6. ADDITIONAL DEFECT REGRESSION TESTS (VALIDATION, PATHS, EDGE CASES)
# ============================================================================

def test_txt_bom_and_titlecase_section_heading():
    parser = TxtParser()
    bom_text = (
        "\ufeffSystem Manual\n\n"
        "1. Project Overview\n\n"
        "This section explains the pipeline.\n\n"
        "2. Steps\n\n"
        "1. Upload the document.\n\n"
        "2. Extract the text.\n"
    )
    pages = parser.parse_text(bom_text.lstrip("\ufeff"))
    # Verify BOM stripped via parse_file using raw UTF-8 BOM bytes
    import tempfile
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as tf:
        tf.write(bom_text.encode("utf-8"))
        tmp_txt = Path(tf.name)
    try:
        file_pages = parser.parse_file(tmp_txt)
        assert file_pages[0].elements[0].type == "heading"
        assert file_pages[0].elements[0].content == "System Manual"
        assert not file_pages[0].elements[0].content.startswith("\ufeff")
    finally:
        tmp_txt.unlink(missing_ok=True)

    elems = pages[0].elements
    assert elems[1].type == "heading"
    assert elems[1].content == "1. Project Overview"
    assert elems[3].type == "heading"
    assert elems[3].content == "2. Steps"
    # Items followed by another numbered item stay numbered list items, not headings
    assert any(e.type == "list" and e.list_type == "numbered" for e in elems) or all(
        not (e.type == "heading" and "Upload the document" in e.content) for e in elems
    )


def test_docx_short_caps_and_paren_numbered_list(tmp_path):
    import docx
    d = docx.Document()
    d.add_paragraph("NOTE:")
    d.add_paragraph("OK.")
    d.add_paragraph("(1) First paren item")
    d.add_paragraph("(2) Second paren item")
    out_docx = tmp_path / "edge.docx"
    d.save(str(out_docx))

    pages = DocxParser().parse(out_docx, tmp_path / "assets")
    elems = pages[0].elements
    headings = [e for e in elems if e.type == "heading"]
    assert not any(h.content in ("NOTE:", "OK.") for h in headings)
    lists = [e for e in elems if e.type == "list" and e.list_type == "numbered"]
    assert len(lists) == 1
    assert lists[0].items == ["First paren item", "Second paren item"]


def test_pdf_font_name_populated_and_paren_list(tmp_path):
    import fitz
    d = fitz.open()
    pg = d.new_page(width=595.32, height=841.92)
    pg.insert_text((50, 70), "Font Metadata Title", fontsize=18, fontname="helv")
    pg.insert_text((50, 110), "Body text in Helvetica.", fontsize=11, fontname="helv")
    pg.insert_textbox(fitz.Rect(50, 140, 400, 200), "(1) First item\n(2) Second item", fontsize=11, fontname="helv")
    out_pdf = tmp_path / "edge.pdf"
    d.save(str(out_pdf))
    d.close()

    pages = PdfParser().parse(out_pdf, tmp_path / "assets")
    elems = pages[0].elements
    hdr = next(e for e in elems if e.type == "heading")
    assert hdr.formatting is not None
    assert hdr.formatting.font_name is not None and "Helvetica" in hdr.formatting.font_name
    num_lists = [e for e in elems if e.type == "list" and e.list_type == "numbered"]
    assert len(num_lists) == 1
    assert num_lists[0].items == ["First item", "Second item"]


def test_pdf_ocr_skip_status_consistency(tmp_path):
    import io
    with open(FIXTURES_DIR / "scanned_page.pdf", "rb") as f:
        up = client.post("/api/v1/documents/upload", files={"file": ("scanned_page.pdf", f, "application/pdf")})
    assert up.status_code == 200
    doc_id = up.json()["document_id"]
    try:
        res = client.post(f"/api/v1/documents/{doc_id}/extract", json={"ocr_mode": "skip"})
        assert res.status_code == 200
        meta = res.json()["metadata"]
        assert meta["ocr_applied"] is False
        assert meta["ocr_needed"] is True
        assert meta["status"] == "warning"
    finally:
        client.delete(f"/api/v1/documents/{doc_id}")


def test_image_asset_path_posix_and_heading_heuristic(tmp_path):
    # Verify real mixed-image sample uses POSIX forward slashes in asset paths
    with open(FIXTURES_DIR / "sample_scanned.png", "rb") as f:
        up = client.post("/api/v1/documents/upload", files={"file": ("sample_scanned.png", f, "image/png")})
    assert up.status_code == 200
    doc_id = up.json()["document_id"]
    try:
        ex = client.post(f"/api/v1/documents/{doc_id}/extract", json={})
        assert ex.status_code == 200
        pages = ex.json()["pages"]
        for elem in pages[0]["elements"]:
            fp = elem.get("file_path")
            if fp:
                assert "\\" not in fp, f"Backslash found in asset file_path: {fp}"
                assert fp.startswith("storage/documents/"), f"Unexpected asset prefix: {fp}"
    finally:
        client.delete(f"/api/v1/documents/{doc_id}")


def test_engine_counts_table_headers_and_empty_doc_warning():
    engine = DocumentProcessingEngine()
    # 2. Verify empty whitespace paste raises ValueError
    with pytest.raises(ValueError, match="empty"):
        engine.handle_paste("BlankNote", "   ")

    # Upload whitespace-only txt file directly to verify empty extraction warning
    meta_ws = engine.handle_upload("whitespace.txt", b"   \n\n  ")
    try:
        int_ws = engine.extract(meta_ws.document_id)
        assert int_ws.metadata.total_words == 0
        assert int_ws.metadata.status == "warning"
        assert int_ws.metadata.warning_message is not None
    finally:
        engine.store.delete_document(meta_ws.document_id)

    # Verify table header words are included in stats
    with open(FIXTURES_DIR / "sample.docx", "rb") as f:
        meta_docx = engine.handle_upload("sample.docx", f.read())
    try:
        int_docx = engine.extract(meta_docx.document_id)
        expected_words = sum(
            len(getattr(e, "content", "").split())
            if hasattr(e, "content")
            else (
                len(" ".join(getattr(e, "items", [])).split())
                if hasattr(e, "items")
                else (
                    len(" ".join(list(getattr(e, "headers", [])) + [" ".join(r) for r in getattr(e, "rows", [])]).split())
                    if hasattr(e, "rows")
                    else 0
                )
            )
            for p in int_docx.pages
            for e in p.elements
        )
        assert int_docx.metadata.total_words == expected_words
    finally:
        engine.store.delete_document(meta_docx.document_id)


def test_api_upload_validation_and_corrupted_files(monkeypatch):
    # 1. Unsupported format -> 400
    r_bad_ext = client.post(
        "/api/v1/documents/upload",
        files={"file": ("malware.exe", b"MZ1234", "application/octet-stream")},
    )
    assert r_bad_ext.status_code == 400
    assert "Unsupported file format" in r_bad_ext.json()["detail"]

    # 2. Empty file -> 400
    r_empty = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert r_empty.status_code == 400

    # 3. Oversized file -> 413
    from app.api.document_router import engine as router_engine
    monkeypatch.setattr(router_engine, "MAX_UPLOAD_SIZE_BYTES", 10)
    r_big = client.post(
        "/api/v1/documents/upload",
        files={"file": ("big.txt", b"0123456789ABCDEF", "text/plain")},
    )
    assert r_big.status_code == 413
    monkeypatch.setattr(router_engine, "MAX_UPLOAD_SIZE_BYTES", 50 * 1024 * 1024)

    # 4. Empty pasted text -> 400
    r_empty_paste = client.post("/api/v1/documents/upload", data={"pasted_text": "   ", "title": "Empty"})
    assert r_empty_paste.status_code == 400

    # 5. Corrupted PDF -> 422 on extract & status='error'
    r_corrupt = client.post(
        "/api/v1/documents/upload",
        files={"file": ("corrupt.pdf", b"not-a-real-pdf", "application/pdf")},
    )
    assert r_corrupt.status_code == 200
    c_id = r_corrupt.json()["document_id"]
    try:
        r_ex = client.post(f"/api/v1/documents/{c_id}/extract", json={})
        assert r_ex.status_code == 422
        meta = client.get(f"/api/v1/documents/{c_id}").json()
        assert meta["status"] == "error"
        assert meta["error_message"] is not None
    finally:
        client.delete(f"/api/v1/documents/{c_id}")

    # 6. Invalid doc_id (path traversal attempt) -> 400
    r_inv = client.get("/api/v1/documents/DOC$BAD!")
    assert r_inv.status_code == 400

