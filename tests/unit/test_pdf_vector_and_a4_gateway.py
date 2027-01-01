from pathlib import Path
import pymupdf
from fastapi.testclient import TestClient

from app.main import app
from app.document_processor.engine import DocumentProcessingEngine
from app.document_processor.document_to_plotter import (
    DocumentToPlotterConverter,
    DocumentToPlotterOptions,
)
from app.document_processor.pdf_vector_utils import (
    extract_pdf_vector_diagrams,
    extract_positioned_lines_from_raw_block,
    synthesize_matrix_bracket_strokes,
)
from app.models.schemas import PageLayoutConfig, MachineSettings, StrokeStyle


def _build_synthetic_vector_math_pdf() -> bytes:
    """Builds a 1-page Letter PDF with vector shapes, dashed oval, thin underline, matrix & equation."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)  # US Letter

    # 1. Outer double border using thin dark filled rects (Word style) & white highlight fill
    page.draw_rect(pymupdf.Rect(24, 24, 588, 27), color=None, fill=(0, 0, 0))
    page.draw_rect(pymupdf.Rect(24, 765, 588, 768), color=None, fill=(0, 0, 0))
    # White code highlight fill (must be skipped by vector extractor)
    page.draw_rect(pymupdf.Rect(70, 200, 500, 218), color=None, fill=(1, 1, 1))
    # Stroked diagram rectangle + dashed circle/oval
    page.draw_rect(pymupdf.Rect(100, 300, 220, 350), color=(0, 0, 0), width=1.2)
    page.draw_oval(pymupdf.Rect(260, 300, 380, 350), color=(0, 0, 0), dashes="[2.25 2.25] 0", width=1.0)

    # 2. Indented code lines & footer page number at y=735 ( > 220 mm! )
    page.insert_text((72, 100), "1. Equation Test", fontsize=14)
    page.insert_text((72, 212), "if x > 0:", fontsize=12)
    page.insert_text((88, 228), "return x", fontsize=12)
    page.insert_text((300, 740), "42", fontsize=11)

    return doc.tobytes()


def test_native_pdf_vector_extraction_skips_white_bg_and_preserves_dashes():
    pdf_bytes = _build_synthetic_vector_math_pdf()
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page = doc[0]
    vecs = extract_pdf_vector_diagrams(page, page_num=1)

    frame_vecs = [v for v in vecs if v["diagram_id"].startswith("VEC_FRAME")]
    body_vecs = [v for v in vecs if not v["diagram_id"].startswith("VEC_FRAME")]

    assert len(frame_vecs) == 1
    assert len(frame_vecs[0]["vector_strokes"]) >= 2

    # Dashed oval produces multiple dash segments (> 4 strokes across body diagrams)
    total_body_strokes = sum(len(v["vector_strokes"]) for v in body_vecs)
    assert total_body_strokes >= 5

    # White background rect [70, 200, 500, 218] must NOT emit a diagram stroke
    for v in body_vecs:
        bx0, by0, bx1, by1 = v["bbox"]
        assert not (abs(bx0 - 70.0) < 2.0 and abs(by0 - 200.0) < 2.0 and abs(bx1 - 500.0) < 2.0)


def test_side_by_side_tables_split_and_preserve_clean_cells(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Draw two distinct ruled tables side-by-side separated by > 40pt gap
    def draw_table(x0, y0, col_w, row_h, headers, row):
        x1 = x0 + 2 * col_w
        y1 = y0 + 2 * row_h
        for yy in (y0, y0 + row_h, y1):
            page.draw_line((x0, yy), (x1, yy), color=(0, 0, 0), width=1)
        for xx in (x0, x0 + col_w, x1):
            page.draw_line((xx, y0), (xx, y1), color=(0, 0, 0), width=1)
        page.insert_text((x0 + 8, y0 + 13), headers[0], fontsize=10)
        page.insert_text((x0 + col_w + 8, y0 + 13), headers[1], fontsize=10)
        page.insert_text((x0 + 8, y0 + row_h + 13), row[0], fontsize=10)
        page.insert_text((x0 + col_w + 8, y0 + row_h + 13), row[1], fontsize=10)

    draw_table(72, 200, 70, 20, ["id", "Name"], ["101", "Raju"])
    draw_table(300, 200, 70, 20, ["id", "marks"], ["102", "92"])

    engine = DocumentProcessingEngine()
    meta = engine.handle_upload("side_tables.pdf", doc.tobytes())
    idoc = engine.extract(meta.document_id)
    tables = [e for e in idoc.pages[0].elements if e.type == "table"]

    assert len(tables) == 2
    assert tables[0].headers == ["id", "Name"]
    assert tables[0].rows == [["101", "Raju"]]
    assert tables[1].headers == ["id", "marks"]
    assert tables[1].rows == [["102", "92"]]


def test_fixed_a4_gateway_preserves_dimensions_bottom_footer_and_gcode_rotation():
    pdf_bytes = _build_synthetic_vector_math_pdf()
    engine = DocumentProcessingEngine()
    meta = engine.handle_upload("a4_layout_test.pdf", pdf_bytes)
    idoc = engine.extract(meta.document_id)

    converter = DocumentToPlotterConverter()
    a4 = PageLayoutConfig(
        page_width_mm=210.0,
        page_height_mm=297.0,
        margin_top_mm=15.0,
        margin_bottom_mm=15.0,
        margin_left_mm=15.0,
        margin_right_mm=15.0,
    )
    machine = MachineSettings(work_area_x_max=300.0, work_area_y_max=220.0)
    opts = DocumentToPlotterOptions(
        page_number=1,
        target_layout=a4,
        auto_fit_bed=False,
        style=StrokeStyle(font_family="hershey_simplex"),
        machine=machine,
    )
    res = converter.convert_document(idoc, opts)

    # SVG and RenderedStrokes strictly remain Portrait A4 (210 x 297 mm)
    assert res.rendered.layout.page_width_mm == 210.0
    assert res.rendered.layout.page_height_mm == 297.0
    assert 'width="210.0mm"' in res.svg.svg_content
    assert 'height="297.0mm"' in res.svg.svg_content

    # Footer / bottom border sits cleanly past 220 mm on A4 without being squished up
    assert res.rendered.bounds.y_max > 240.0

    # G-code automatically rotates 90 deg for the 300x220 bed so validation still succeeds
    assert res.gcode.validation.is_valid is True
    assert any("rotated 90" in w for w in res.warnings)


def test_synthesize_tall_matrix_brackets():
    pieces = [
        {"kind": "[", "x0": 435.0, "y0": 101.6, "x1": 439.7, "y1": 116.3},
        {"kind": "[", "x0": 435.0, "y0": 113.1, "x1": 439.7, "y1": 127.8},
        {"kind": "[", "x0": 435.0, "y0": 121.6, "x1": 439.7, "y1": 136.3},
        {"kind": "]", "x0": 463.2, "y0": 101.6, "x1": 467.8, "y1": 116.3},
        {"kind": "]", "x0": 463.2, "y0": 121.6, "x1": 467.8, "y1": 136.3},
    ]
    strokes = synthesize_matrix_bracket_strokes(pieces)
    assert len(strokes) == 2
    assert len(strokes[0]) == 4
    assert strokes[0][0][0] > strokes[0][1][0]  # Left bracket hooks right
    assert strokes[1][0][0] < strokes[1][1][0]  # Right bracket hooks left


def test_document_page_preview_endpoint():
    client = TestClient(app)
    pdf_bytes = _build_synthetic_vector_math_pdf()
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("preview_test.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["document_id"]

    prev = client.get(f"/api/v1/documents/{doc_id}/pages/1/preview")
    assert prev.status_code == 200
    assert prev.headers["content-type"].startswith("image/png")
    assert prev.content[:8] == b"\x89PNG\r\n\x1a\n"
