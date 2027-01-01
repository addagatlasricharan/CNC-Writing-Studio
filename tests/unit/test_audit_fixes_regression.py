"""Regression tests for P0, P1, P2, and P3 findings from the universal project audit."""
import asyncio
import io
import json
import os
import random
from pathlib import Path

import cv2
import docx
import numpy as np
import pymupdf
import pytest
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app.main import app
from app.cnc.fluidnc_client import FluidNCClient
from app.document_processor.document_to_plotter import (
    DocumentToPlotterConverter,
    DocumentToPlotterOptions,
)
from app.document_processor.docx_parser import DocxParser
from app.document_processor.engine import DocumentProcessingEngine, UnsupportedFormatError
from app.document_processor.image_parser import ImageParser
from app.document_processor.ocr_helper import OcrService
from app.document_processor.pdf_parser import PdfParser
from app.document_processor.processor import DocumentProcessor
from app.document_processor.txt_parser import TxtParser
from app.document_processor.vectorizer import VectorizationConfig
from app.gcode_generator.gcode_service import GCodeService
from app.models.document_schemas import DocumentPage, ImageElement
from app.models.schemas import (
    BoundingBox,
    DocumentInput,
    FluidNCSettings,
    HumanizeConfig,
    MachineSettings,
    PageLayoutConfig,
    RenderedStrokes,
    RenderingOptions,
    SVGGenerationOptions,
)
from app.renderer.stroke_engine import StrokeEngine
from app.services.pipeline_manager import PipelineManager
from app.svg_generator.svg_service import SVGService

FIXTURES = Path(__file__).resolve().parent / "fixtures"
client = TestClient(app, raise_server_exceptions=False)


# --- Hosting Removal & LAN-only Config ---

def test_cloud_hosting_files_removed_and_lan_config():
    root = Path(__file__).resolve().parents[2]
    for cloud_file in ("render.yaml", "vercel.json", "netlify.toml", "Procfile", ".vercelignore"):
        assert not (root / cloud_file).exists(), f"{cloud_file} should be removed for LAN-only operation"
    cfg_js = (root / "frontend" / "config.js").read_text(encoding="utf-8")
    assert "onrender.com" not in cfg_js
    assert 'API_BASE_URL: ""' in cfg_js


# --- P1: OCR, Image, PDF, DOCX, Plotter, Glyphs ---

def test_ocr_normalization_preserves_unseen_prose_and_code():
    cases = [
        ("Option 1 A is active", "Option 1 A is active"),
        ("Room I B was booked", "Room I B was booked"),
        ("Grade 1 Math exam", "Grade 1 Math exam"),
        ("See Section l Introduction", "See Section l Introduction"),
        ("Use 3D CAD and 24V PSU, 16px, 2nd rev", "Use 3D CAD and 24V PSU, 16px, 2nd rev"),
        ("C++ ptr->val, a!=b", "C++ ptr->val, a!=b"),
        ("Wait... ok", "Wait... ok"),
        ("O2 sensor at 100Hz", "O2 sensor at 100Hz"),
        ("Value: 1,000,000 and 1,250", "Value: 1,000,000 and 1,250"),
    ]
    for raw, expected in cases:
        out = OcrService.normalize_text(OcrService.restore_word_spaces(raw))
        assert out == expected, f"{raw!r} mutated to {out!r}"

    # Multiline normalize_text must normalize operators on each line (not just restore_word_spaces)
    ml = OcrService.normalize_text("a -> b\nx <= 10")
    assert "→" in ml and "≤" in ml


def test_ocr_handles_rgba_transparent_and_thin_strips(tmp_path):
    font_path = r"C:\Windows\Fonts\arial.ttf"
    font = ImageFont.truetype(font_path, 24) if os.path.exists(font_path) else ImageFont.load_default()
    rgba = Image.new("RGBA", (620, 75), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).text((25, 22), "Transparent Header", fill=(15, 15, 15, 255), font=font)
    p = tmp_path / "rgba_strip.png"
    rgba.save(p)
    res = OcrService.extract_text(p)
    assert len(res) >= 1
    combined = " ".join(r["text"] for r in res).lower()
    assert "transparent" in combined


def test_image_parser_multi_diagram_and_grid_table(tmp_path):
    # Two separated diagrams
    im = np.full((600, 900, 3), 255, dtype=np.uint8)
    cv2.putText(im, "System Architecture", (40, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.rectangle(im, (40, 80), (350, 240), (0, 0, 0), 2)
    cv2.circle(im, (195, 160), 45, (0, 0, 200), 2)
    cv2.putText(im, "Middle prose between diagrams.", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.rectangle(im, (480, 360), (840, 560), (0, 0, 0), 2)
    cv2.line(im, (480, 360), (840, 560), (0, 150, 0), 2)
    p_2d = tmp_path / "two_diag.png"
    cv2.imwrite(str(p_2d), im)
    pg_2d = ImageParser().parse(p_2d, tmp_path / "a_2d")[0]
    diags = [e for e in pg_2d.elements if e.type == "diagram" and e.diagram_id.startswith("DIAG_")]
    assert len(diags) == 2

    # Ruled table image
    im_t = np.full((300, 680, 3), 255, dtype=np.uint8)
    for y in (40, 95, 150, 205):
        cv2.line(im_t, (40, y), (640, y), (0, 0, 0), 2)
    for x in (40, 240, 440, 640):
        cv2.line(im_t, (x, 40), (x, 205), (0, 0, 0), 2)
    for idx, (a, b, c) in enumerate([("Item", "Qty", "Price"), ("Bolt", "10", "50"), ("Motor", "2", "1200")]):
        yy = 78 + idx * 55
        cv2.putText(im_t, a, (60, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(im_t, b, (260, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(im_t, c, (460, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    p_tbl = tmp_path / "tbl.png"
    cv2.imwrite(str(p_tbl), im_t)
    pg_tbl = ImageParser().parse(p_tbl, tmp_path / "a_tbl")[0]
    assert any(e.type == "table" for e in pg_tbl.elements)


def test_scanned_pdf_bbox_uses_pt_to_mm_and_multi_column_not_eaten_as_table(tmp_path):
    # Scanned PDF bbox scaling
    res_sc = PdfParser().parse(FIXTURES / "scanned_page.pdf", tmp_path / "sc", ocr_mode="auto")[0]
    txt_el = next(e for e in res_sc.elements if e.type in ("heading", "paragraph") and e.bbox)
    conv = DocumentToPlotterConverter()
    actual = conv._get_element_bbox_mm(txt_el, res_sc, "pdf")
    expected = tuple(round(v * (res_sc.width_mm / res_sc.width_pt), 2) for v in txt_el.bbox)
    assert actual == expected

    # 3-column PDF reading order (not eaten as a table!)
    d3 = pymupdf.open()
    pg = d3.new_page(width=595, height=842)
    pg.insert_text((40, 50), "Three Column Report", fontsize=16)
    for x, lines in [
        (40, ["Col1 LineA", "Col1 LineB", "Col1 LineC"]),
        (220, ["Col2 LineA", "Col2 LineB", "Col2 LineC"]),
        (400, ["Col3 LineA", "Col3 LineB", "Col3 LineC"]),
    ]:
        for i, ln in enumerate(lines):
            pg.insert_text((x, 100 + i * 30), ln, fontsize=11)
    p3 = tmp_path / "three_col.pdf"
    d3.save(str(p3)); d3.close()
    res3 = PdfParser().parse(p3, tmp_path / "p3")[0]
    assert not any(e.type == "table" for e in res3.elements)
    joined = " ".join(getattr(e, "content", "") for e in res3.elements)
    assert joined.index("Col1 LineA") < joined.index("Col2 LineA") < joined.index("Col3 LineA")

    # Unrelated bottom/top tables must NOT be linked as continuation
    dfp = pymupdf.open()
    for p_i, (hdrs, row) in enumerate([
        (["Country", "Capital", "Pop"], ["India", "Delhi", "1400M"]),
        (["Part", "Voltage", "Current"], ["ESP32", "3.3V", "250mA"]),
    ]):
        pg = dfp.new_page(width=595, height=842)
        y0 = 650 if p_i == 0 else 60
        for y in (y0, y0 + 25, y0 + 50):
            pg.draw_line((50, y), (500, y), color=(0, 0, 0), width=1)
        for x in (50, 200, 350, 500):
            pg.draw_line((x, y0), (x, y0 + 50), color=(0, 0, 0), width=1)
        for ci, txt in enumerate(hdrs):
            pg.insert_text((60 + ci * 150, y0 + 17), txt, fontsize=10)
        for ci, txt in enumerate(row):
            pg.insert_text((60 + ci * 150, y0 + 42), txt, fontsize=10)
    pfp = tmp_path / "unrelated.pdf"
    dfp.save(str(pfp)); dfp.close()
    resfp = PdfParser().parse(pfp, tmp_path / "fp")
    t1 = next(e for e in resfp[0].elements if e.type == "table")
    t2 = next(e for e in resfp[1].elements if e.type == "table")
    assert t1.table_id != t2.table_id
    assert not t1.continues_on_next_page
    assert not t2.continued_from_previous_page


def test_diagram_intact_no_double_crop_and_docx_caption_skipped(tmp_path):
    from app.core.config import WORKSPACE_DIR
    import shutil

    audit_dir = WORKSPACE_DIR / "storage" / "documents" / "_TEST_AUDIT_REG_TMP"
    try:
        audit_dir.mkdir(parents=True, exist_ok=True)
        pg_mix = ImageParser().parse(FIXTURES / "sample_scanned.png", audit_dir)[0]
        conv = DocumentToPlotterConverter()
        rc = conv.convert_page(pg_mix, "T", "s.png", "image", 1, DocumentToPlotterOptions(diagram_vector_mode="centerline"))
        ro = conv.convert_page(pg_mix, "T", "s.png", "image", 1, DocumentToPlotterOptions(diagram_vector_mode="outline"))
        # Outline mode must NOT lose strokes to double-cropping
        assert ro.rendered.stroke_count >= int(rc.rendered.stroke_count * 0.95) or ro.rendered.stroke_count >= 180
        assert not any("could not be located" in w for w in ro.warnings)

        # DOCX auto-generated placeholder caption must NOT be plotted
        im_p = audit_dir / "docx_img_1.png"
        cv2.imwrite(str(im_p), np.full((80, 120, 3), 120, dtype=np.uint8))
        pg_dx = DocumentPage(page_number=1, elements=[
            ImageElement(
                image_id="IMG_1",
                file_path="storage/documents/_TEST_AUDIT_REG_TMP/docx_img_1.png",
                caption="Embedded Graphic 1",
            )
        ])
        rdx = conv.convert_page(pg_dx, "T", "t.docx", "docx", 1)
        assert rdx.rendered.stroke_count == 0
    finally:
        if audit_dir.exists():
            shutil.rmtree(audit_dir, ignore_errors=True)


# --- P2: Unsupported Extensions, TXT/MD/UTF-16/Pagination, DOCX, RNG, Glyph Warnings, Persistence ---

def test_unsupported_doc_and_rtf_rejected_cleanly():
    eng = DocumentProcessingEngine()
    with pytest.raises(UnsupportedFormatError):
        eng.detect_source_type("legacy.doc")
    with pytest.raises(UnsupportedFormatError):
        eng.detect_source_type("notes.rtf")


def test_txt_fences_tables_lists_utf16_pagination(tmp_path):
    tp = TxtParser()
    # Fenced code + GFM table + uppercase numbered list + acronym
    md = (
        "SETUP\n\n"
        "1. POWER ON\n2. PRESS START\n3. WAIT FOR HOME\n\n"
        "```python\n# not a heading\n- not a bullet\n```\n\n"
        "| Col1 | Col2 |\n|---|---|\n| A | B |\n\n"
        "NASA\n\nThis agency explores space.\n"
    )
    elems = tp.parse_text(md)[0].elements
    assert any(e.type == "list" and e.list_type == "numbered" and len(e.items) == 3 for e in elems)
    assert any(e.type == "table" and e.headers == ["Col1", "Col2"] and e.rows == [["A", "B"]] for e in elems)
    assert not any(e.type == "heading" and "not a heading" in e.content for e in elems)
    assert not any(e.type == "heading" and e.content == "NASA" for e in elems)

    # UTF-16 BOM decoded cleanly
    u16 = tmp_path / "u16.txt"
    u16.write_bytes("Hello UTF-16 World".encode("utf-16"))
    res_u16 = tp.parse_file(u16)[0].elements
    assert "Hello UTF-16 World" in getattr(res_u16[0], "content", "")

    # Long TXT auto-paginates across multiple pages
    long_txt = "\n\n".join(f"Paragraph {i}: " + "word " * 25 for i in range(60))
    assert len(tp.parse_text(long_txt)) > 1


def test_docx_headers_footers_hyperlinks_gridspan_sections(tmp_path):
    d = docx.Document()
    d.sections[0].header.paragraphs[0].text = "CONFIDENTIAL HEADER"
    d.sections[0].footer.paragraphs[0].text = "Page Footer Text"

    p_hl = d.add_paragraph("Visit ")
    hl = OxmlElement("w:hyperlink")
    r_id = d.part.relate_to("https://example.com", docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hl.set(qn("r:id"), r_id)
    new_r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "Example Portal"
    new_r.append(t)
    hl.append(new_r)
    p_hl._p.append(hl)
    p_hl.add_run(" for updates.")

    tbl = d.add_table(rows=2, cols=3)
    tbl.cell(0, 0).merge(tbl.cell(0, 1)).text = "Merged Header"
    tbl.cell(0, 2).text = "Notes"
    tbl.cell(1, 0).text = "A"; tbl.cell(1, 1).text = "B"; tbl.cell(1, 2).text = "C"

    s2 = d.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    s2.page_width = docx.shared.Inches(11)
    s2.page_height = docx.shared.Inches(8.5)
    d.add_paragraph("Landscape section content")

    p_dx = tmp_path / "complex.docx"
    d.save(str(p_dx))
    pages = DocxParser().parse(p_dx, tmp_path / "dx_assets")
    all_elems = [e for p in pages for e in p.elements]
    all_txt = " ".join(getattr(e, "content", "") for e in all_elems)
    assert "CONFIDENTIAL HEADER" in all_txt
    assert "Page Footer Text" in all_txt
    hl_p = next(e for e in all_elems if "Visit" in getattr(e, "content", ""))
    assert any("Example Portal" in r.text for r in (hl_p.runs or []))
    tbl_el = next(e for e in all_elems if e.type == "table")
    assert len(tbl_el.headers) == 3 and len(tbl_el.rows[0]) == 3
    assert any(p.width_mm > p.height_mm for p in pages)


def test_stroke_engine_local_rng_and_missing_glyph_warning():
    random.seed(12345)
    before = random.random()
    random.seed(12345)
    doc = DocumentProcessor().process(DocumentInput(text="Hello ₹100 café"))
    ren = StrokeEngine().render(doc, RenderingOptions(humanize=HumanizeConfig(enabled=True, random_seed=999)))
    after = random.random()
    assert before == after, "StrokeEngine.render() must not mutate global random state"
    assert "₹" in ren.unsupported_glyphs and "é" in ren.unsupported_glyphs


def test_pipeline_manager_persists_fluidnc_settings(tmp_path, monkeypatch):
    mgr = PipelineManager()
    mgr.profiles_file = tmp_path / "machine_profiles.json"
    mgr.save_machine_settings(MachineSettings(profile_name="Custom Bed", work_area_x_max=250.0))
    mgr.update_fluidnc_settings(FluidNCSettings(ip_address="192.168.1.77", port=23, connection_type="telnet", use_mock=True))

    mgr2 = PipelineManager()
    mgr2.profiles_file = tmp_path / "machine_profiles.json"
    mgr2._load_profiles()
    assert mgr2.machine_settings.profile_name == "Custom Bed"
    assert mgr2.fluidnc_settings.ip_address == "192.168.1.77"
    assert mgr2.fluidnc_settings.connection_type == "telnet"


def test_vectorizer_config_forbids_unknown_fields():
    with pytest.raises(Exception):
        VectorizationConfig(detail_level="extra_high")


# --- P0: Security & Machine Safety ---

def test_svg_xss_gcode_injection_and_park_bounds():
    rs = RenderedStrokes(
        strokes=[[(20.0, 20.0), (40.0, 40.0)]],
        bounds=BoundingBox(x_min=20, y_min=20, x_max=40, y_max=40),
        stroke_count=1,
        point_count=2,
        layout=PageLayoutConfig(),
    )
    svg = SVGService().generate(rs, SVGGenerationOptions(stroke_color='red"><script>alert(1)</script><g x="'))
    assert "<script>" not in svg.svg_content

    g_inj = GCodeService().validate_and_generate(
        rs, MachineSettings(pen_mechanism="servo_pwm", pen_up_command="M5\nG0 X9999 Y9999")
    )
    assert not g_inj.validation.is_valid and "X9999" not in g_inj.gcode

    g_park = GCodeService().validate_and_generate(
        rs, MachineSettings(work_area_x_max=100, work_area_y_max=100, safe_park_x=500, safe_park_y=500)
    )
    assert not g_park.validation.is_valid


def test_api_lfi_raster_cap_and_invalid_doc_id_codes():
    r_lfi = client.post("/api/pipeline/vectorize-image", json={"image_path": r"C:\Windows\win.ini"})
    assert r_lfi.status_code == 403

    r_oom = client.post(
        "/api/pipeline/export-raster-png",
        json={
            "strokes": {
                "strokes": [[(10, 10), (20, 20)]],
                "bounds": {"x_min": 10, "y_min": 10, "x_max": 20, "y_max": 20},
                "stroke_count": 1,
                "point_count": 2,
                "layout": {"page_width_mm": 2000, "page_height_mm": 2000},
            },
            "dpi": 800,
        },
    )
    assert r_oom.status_code == 400

    for method, url, kwargs in [
        ("GET", "/api/v1/documents/BAD$ID", {}),
        ("GET", "/api/v1/documents/BAD$ID/raw", {}),
        ("GET", "/api/v1/documents/BAD$ID/content", {}),
        ("PUT", "/api/v1/documents/BAD$ID/content", {"json": {"pages": []}}),
        ("GET", "/api/v1/documents/BAD$ID/pages/1/preview", {}),
        ("POST", "/api/v1/documents/BAD$ID/extract", {}),
        ("DELETE", "/api/v1/documents/BAD$ID", {}),
        ("POST", "/api/v1/documents/BAD$ID/send-to-plotter", {"json": {"page_number": 1}}),
    ]:
        assert client.request(method, url, **kwargs).status_code == 400, f"{method} {url} should return 400"


def test_fluidnc_status_parser_and_mock_safety():
    fc = FluidNCClient(FluidNCSettings(ip_address="192.168.1.10", port=23, connection_type="telnet", use_mock=True))

    garbage = fc.parse_grbl_status("<html>404 Not Found</html>")
    assert garbage.connected is False and garbage.state == "Offline"

    home = fc.parse_grbl_status("<Home|MPos:10.0,20.0,3.0|WCO:5.0,5.0,0.0|FS:100,0>")
    assert home.connected is True and home.state == "Home"
    assert home.mpos == (10.0, 20.0, 3.0) and home.wpos == (5.0, 15.0, 3.0)

    door = fc.parse_grbl_status("<Door:0|MPos:1.0,2.0,3.0|FS:0,0>")
    assert door.connected is True and door.state == "Door"

    res_estop = asyncio.run(fc.send_command("M112"))
    assert res_estop["status"] == "ok"
    assert fc.mock_controller.state == "Alarm"

    res_blocked = asyncio.run(fc.send_command("G1 X10 Y10 F1000"))
    assert res_blocked["status"] == "error"

    res_unlock = asyncio.run(fc.send_command("$X"))
    assert res_unlock["status"] == "ok" and fc.mock_controller.state == "Idle"
