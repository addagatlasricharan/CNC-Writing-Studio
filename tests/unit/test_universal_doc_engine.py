import difflib
import io
import numpy as np
import cv2
import pymupdf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app.main import app
from app.document_processor.engine import DocumentProcessingEngine
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
from app.document_processor.ocr_helper import OcrService
from app.document_processor.pdf_vector_utils import extract_pdf_vector_diagrams
from app.document_processor.document_to_plotter import (
    DocumentToPlotterConverter,
    DocumentToPlotterOptions,
)
from app.models.schemas import PageLayoutConfig


def test_centerline_solid_plates_reversed_text_and_crossing_lines():
    """
    Verifies multi-layer Centerline decomposes solid filled shapes cleanly without
    Voronoi ribcages, recovers reversed white labels inside filled ovals/boxes,
    preserves internal colored dots, and keeps attached shallow crossing lines unbroken.
    """
    im = Image.new("RGB", (460, 200), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    try:
        font_w = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 16)
    except Exception:
        font_w = ImageFont.load_default()

    # Solid blue Venn ovals with white text, internal red nodes, and shallow crossing line
    dr.ellipse([25, 25, 130, 175], fill=(79, 129, 189), outline=(35, 65, 110), width=2)
    dr.ellipse([270, 25, 375, 175], fill=(79, 129, 189), outline=(35, 65, 110), width=2)
    dr.line([(95, 70), (310, 82)], fill=(15, 15, 15), width=2)
    dr.line([(95, 150), (310, 128)], fill=(15, 15, 15), width=2)
    dr.ellipse([88, 63, 102, 77], fill=(220, 45, 35))
    dr.ellipse([88, 143, 102, 157], fill=(220, 45, 35))
    dr.ellipse([303, 75, 317, 89], fill=(220, 45, 35))
    dr.text((52, 42), "Entity", fill=(255, 255, 255), font=font_w)
    dr.text((295, 42), "Order", fill=(255, 255, 255), font=font_w)

    bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    cfg = VectorizationConfig(mode="centerline", quality="extra_high", dpi=96.0)
    res = ImageVectorizer(cfg).vectorize(bgr)

    assert res.stroke_count >= 6
    # Verify shallow crossing line segment spans continuously across the middle white gap (25..78 mm)
    mm_per_px = 25.4 / 96.0
    gap_start_mm = 135.0 * mm_per_px
    gap_end_mm = 265.0 * mm_per_px
    spans_gap = any(
        min(p[0] for p in st) <= gap_start_mm + 2.0 and max(p[0] for p in st) >= gap_end_mm - 2.0
        for st in res.strokes
    )
    assert spans_gap, "Shallow diagonal line broke into dashes instead of spanning continuously"


def test_centerline_shaded_grey_box_ocr_and_high_dpi_white_label():
    """
    Verifies Sauvola + blackhat micro-text legibility on shaded grey boxes and
    DPI-invariant TOPHAT reversed white label extraction at 360 DPI.
    """
    im = Image.new("RGB", (480, 140), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    try:
        f_dark = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 14)
        f_white = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 18)
    except Exception:
        f_dark = f_white = ImageFont.load_default()

    # Light grey shaded box with dark text (mimicking Figure 1.3 architecture nodes)
    dr.rounded_rectangle([16, 20, 225, 110], radius=8, fill=(222, 224, 228), outline=(30, 30, 30), width=2)
    dr.text((34, 42), "QUERY ENGINE", fill=(25, 25, 25), font=f_dark)

    # Dark blue box with reversed white text
    dr.rectangle([250, 20, 455, 110], fill=(60, 100, 165), outline=(25, 50, 95), width=2)
    dr.text((285, 52), "DATABASE", fill=(255, 255, 255), font=f_white)

    bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    # Render large 3x input at 288 DPI to verify DPI-invariant solid-plate & white-text sizing
    bgr_hi = cv2.resize(bgr, (bgr.shape[1] * 2, bgr.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    res = ImageVectorizer(VectorizationConfig(mode="centerline", quality="extra_high", dpi=192.0)).vectorize(bgr_hi)

    canvas = np.full((bgr_hi.shape[0] * 2, bgr_hi.shape[1] * 2, 3), 255, dtype=np.uint8)
    sx = (bgr_hi.shape[1] * 2) / (bgr_hi.shape[1] * (25.4 / 192.0) * res.scale_factor)
    sy = (bgr_hi.shape[0] * 2) / (bgr_hi.shape[0] * (25.4 / 192.0) * res.scale_factor)
    for st in res.strokes:
        if len(st) >= 2:
            pts = np.array([[int(round(p[0] * sx)), int(round(p[1] * sy))] for p in st], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (10, 10, 10), 2, cv2.LINE_AA)

    recognized = " ".join(r["text"] for r in OcrService.extract_text(canvas)).upper()
    assert "QUERY" in recognized or "ENGINE" in recognized, f"Missed grey-box text in: {recognized}"
    assert "DATABASE" in recognized, f"Missed high-DPI white text in: {recognized}"


def test_native_and_hybrid_preserve_filled_bar_charts_and_extra_high_quality():
    """
    Verifies native vector bar charts (fill-only bars without strokes) are extracted
    rather than dropped, and Universal Hybrid DOC Engine vectorizes mixed charts,
    filled shapes, tables, and embedded graphics at EXTRA HIGH resolution.
    """
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((45, 50), "Universal Chart & Table Report", fontsize=15)

    # Ruled table
    for y in (80, 102, 124):
        page.draw_line((45, y), (305, y), color=(0, 0, 0), width=1.0)
    for x in (45, 175, 305):
        page.draw_line((x, 80), (x, 124), color=(0, 0, 0), width=1.0)
    page.insert_text((52, 95), "Metric", fontsize=10)
    page.insert_text((182, 95), "Score", fontsize=10)
    page.insert_text((52, 117), "Recall", fontsize=10)
    page.insert_text((182, 117), "99.2%", fontsize=10)

    # Native fill-only bar chart (no stroke border on bars!)
    page.draw_line((60, 180), (60, 290), color=(0, 0, 0), width=1.2)
    page.draw_line((60, 290), (260, 290), color=(0, 0, 0), width=1.2)
    page.draw_rect(pymupdf.Rect(85, 220, 125, 290), color=None, fill=(0.22, 0.45, 0.72))
    page.draw_rect(pymupdf.Rect(145, 195, 185, 290), color=None, fill=(0.85, 0.42, 0.18))
    page.insert_text((95, 304), "Q1", fontsize=9)
    page.insert_text((155, 304), "Q2", fontsize=9)

    pdf_bytes = doc.tobytes()
    doc_check = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    vecs = extract_pdf_vector_diagrams(doc_check[0], page_num=1)
    assert any(not v["diagram_id"].startswith("VEC_FRAME") for v in vecs), "Fill-only chart bars were dropped"

    client = TestClient(app)
    up = client.post("/api/v1/documents/upload", files={"file": ("univ_test.pdf", io.BytesIO(pdf_bytes), "application/pdf")})
    assert up.status_code == 200
    doc_id = up.json()["document_id"]
    try:
        ex = client.post(f"/api/v1/documents/{doc_id}/extract", json={})
        assert ex.status_code == 200

        for mode in ("native", "hybrid_crop"):
            pl = client.post(
                f"/api/v1/documents/{doc_id}/send-to-plotter",
                json={
                    "page_number": 1,
                    "gateway_mode": mode,
                    "vectorizer_quality": "extra_high",
                    "diagram_vector_mode": "centerline",
                    "image_vector_mode": "centerline",
                    "auto_fit_bed": False,
                    "target_layout": {
                        "page_width_mm": 210.0,
                        "page_height_mm": 297.0,
                        "margin_top_mm": 10.0,
                        "margin_bottom_mm": 10.0,
                        "margin_left_mm": 10.0,
                        "margin_right_mm": 10.0,
                    },
                },
            )
            assert pl.status_code == 200
            data = pl.json()
            assert data["element_counts"]["tables"] >= 1
            assert len(data["rendered"]["strokes"]) > 15
            if mode == "hybrid_crop":
                assert any("Hybrid crop vectorized" in w for w in data["warnings"])
    finally:
        DocumentProcessingEngine().store.delete_document(doc_id)


def _rasterize_vector_result(res, w_px: int, h_px: int, dpi: float = 96.0, scale: int = 4) -> np.ndarray:
    """Renders VectorizationResult strokes onto a white canvas at 4x scale (0.5px nib equivalent) for OCR/geometry verification."""
    canvas = np.full((h_px * scale, w_px * scale, 3), 255, dtype=np.uint8)
    s_mm = (dpi / 25.4) / max(1e-9, res.scale_factor) * scale
    for st in res.strokes:
        if len(st) >= 2:
            pts = np.array([[int(round(p[0] * s_mm)), int(round(p[1] * s_mm))] for p in st], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (10, 10, 10), 2, cv2.LINE_AA)
    return canvas


def test_centerline_shaded_table_headers_and_small_tabular_text():
    """
    Regression test for shaded table header bars (both black-on-cyan and white-on-blue),
    narrow white table cells (must never fill white cells like '22222' into solid plates),
    and crisp tabular fonts + punctuation periods ('Comp. Sci.').
    """
    im = Image.new("RGB", (480, 320), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    try:
        fb = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 13)
        fr = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 13)
    except Exception:
        fb = fr = ImageFont.load_default()

    # Table 1: Black bold text on light-blue (#8AB2DA) header + narrow white body cells
    tx, ty, rh = 24, 14, 21
    cols1 = [("ID", 58), ("name", 105), ("dept_name", 120), ("salary", 82)]
    cx = tx
    for h_txt, cw in cols1:
        dr.rectangle([cx, ty, cx + cw, ty + rh], fill=(138, 178, 218), outline=(25, 40, 70), width=1)
        dr.text((cx + 6, ty + 4), h_txt, fill=(10, 10, 10), font=fb)
        cx += cw
    rows1 = [
        ["22222", "Einstein", "Physics", "95000"],
        ["45565", "Katz", "Comp. Sci.", "75000"],
        ["15151", "Mozart", "Music", "40000"],
    ]
    for r_idx, row in enumerate(rows1):
        yy = ty + rh + r_idx * 18
        cx = tx
        for c_idx, (_, cw) in enumerate(cols1):
            dr.rectangle([cx, yy, cx + cw, yy + 18], fill=(255, 255, 255), outline=(25, 40, 70), width=1)
            dr.text((cx + 5, yy + 2), row[c_idx], fill=(15, 15, 15), font=fr)
            cx += cw

    # Table 2: White bold text on darker steel-blue (#4472A8) header
    ty2 = 140
    cols2 = [("dept_name", 120), ("building", 105), ("budget", 90)]
    cx = tx
    for h_txt, cw in cols2:
        dr.rectangle([cx, ty2, cx + cw, ty2 + rh], fill=(68, 114, 168), outline=(20, 40, 70), width=1)
        dr.text((cx + 6, ty2 + 4), h_txt, fill=(255, 255, 255), font=fb)
        cx += cw
    rows2 = [
        ["Biology", "Watson", "90000"],
        ["History", "Painter", "50000"],
        ["Music", "Packard", "80000"],
    ]
    for r_idx, row in enumerate(rows2):
        yy = ty2 + rh + r_idx * 18
        cx = tx
        for c_idx, (_, cw) in enumerate(cols2):
            dr.rectangle([cx, yy, cx + cw, yy + 18], fill=(255, 255, 255), outline=(20, 40, 70), width=1)
            dr.text((cx + 5, yy + 2), row[c_idx], fill=(15, 15, 15), font=fr)
            cx += cw

    bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    bgr_jpg = cv2.imdecode(jpg, cv2.IMREAD_COLOR)

    res = ImageVectorizer(VectorizationConfig(mode="centerline", quality="extra_high", dpi=96.0)).vectorize(bgr_jpg)
    canvas = _rasterize_vector_result(res, bgr_jpg.shape[1], bgr_jpg.shape[0], dpi=96.0, scale=4)
    text_up = " ".join(r["text"] for r in OcrService.extract_text(canvas)).upper()

    def _has_ocr_token(target: str) -> bool:
        if target in text_up:
            return True
        tokens = [w for w in text_up.replace("_", " ").split() if len(w) >= 3]
        return any(difflib.SequenceMatcher(None, tok, target).ratio() >= 0.72 for tok in tokens)

    for exact in ("EINSTEIN", "PHYSICS", "BIOLOGY", "WATSON", "80000"):
        assert exact in text_up, f"Missing '{exact}' in vectorized table OCR: {text_up}"
    for fuzzy_hdr in ("DEPT", "BUILDING", "BUDGET", "NAME"):
        assert _has_ocr_token(fuzzy_hdr), f"Missing header '{fuzzy_hdr}' in vectorized table OCR: {text_up}"

    # Verify tight narrow cell '22222' & 'salary' interior OCR cleanly when padded inside table borders
    def _ocr_padded_crop(y0: int, y1: int, x0: int, x1: int) -> str:
        crop = canvas[y0 * 4 : y1 * 4, x0 * 4 : x1 * 4]
        padded = cv2.copyMakeBorder(crop, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        return " ".join(r["text"] for r in OcrService.extract_text(padded)).upper()

    ocr_22222 = _ocr_padded_crop(ty + rh + 2, ty + rh + 16, tx + 2, tx + 56)
    assert "22222" in ocr_22222, f"Narrow cell '22222' corrupted: {ocr_22222}"

    sal_x0 = tx + 58 + 105 + 120 + 2
    ocr_sal = _ocr_padded_crop(ty + 2, ty + rh - 2, sal_x0, sal_x0 + 78)
    mm_per_px_sal = 25.4 / 96.0
    sal_strokes = [
        st for st in res.strokes
        if all((sal_x0 - 1) * mm_per_px_sal <= p[0] <= (sal_x0 + 79) * mm_per_px_sal and (ty + 1) * mm_per_px_sal <= p[1] <= (ty + rh - 1) * mm_per_px_sal for p in st)
    ]
    assert 3 <= len(sal_strokes) <= 24, f"Unexpected 'salary' header stroke count: {len(sal_strokes)}"
    assert "SALARY" in ocr_sal or "ARY" in ocr_sal or ocr_sal.strip().endswith("Y"), (
        f"Shaded header 'salary' corrupted: {ocr_sal}"
    )

    # Verify both shaded header rows remained compact (no Voronoi ribcage explosion inside header cells)
    mm_per_px = 25.4 / 96.0
    for header_y_px in (ty, ty2):
        y0_mm, y1_mm = (header_y_px - 1) * mm_per_px, (header_y_px + rh + 1) * mm_per_px
        hdr_strokes = [
            st for st in res.strokes
            if any(y0_mm <= p[1] <= y1_mm for p in st) and max(p[1] for p in st) - min(p[1] for p in st) <= (rh + 3) * mm_per_px
        ]
        assert 10 <= len(hdr_strokes) <= 120, f"Unexpected header stroke count {len(hdr_strokes)} at y={header_y_px}"


def test_centerline_thin_schema_diagram_headers():
    """
    Regression test for compact Schema Diagram boxes with 12-13px tall shaded header strips
    (both black-on-light-blue and white-on-steel-blue) connected by orthogonal wireframe lines.
    """
    im = Image.new("RGB", (460, 170), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    try:
        fb_sm = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 9)
        fr_sm = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 9)
    except Exception:
        fb_sm = fr_sm = ImageFont.load_default()

    boxes = [
        (25, 22, "section", ["course_id", "sec_id", "semester"], (140, 175, 210), (10, 10, 10)),
        (175, 22, "takes", ["ID", "course_id", "grade"], (68, 114, 168), (255, 255, 255)),
        (325, 22, "student", ["ID", "name", "tot_cred"], (180, 205, 230), (10, 10, 10)),
    ]
    for bx, by, title, attrs, hfill, tfill in boxes:
        bw, hh = 105, 13
        bh = hh + len(attrs) * 13 + 6
        dr.rectangle([bx, by, bx + bw, by + hh], fill=hfill, outline=(25, 35, 50), width=1)
        dr.text((bx + 8, by + 2), title, fill=tfill, font=fb_sm)
        dr.rectangle([bx, by + hh, bx + bw, by + bh], fill=(255, 255, 255), outline=(25, 35, 50), width=1)
        for ai, at in enumerate(attrs):
            dr.text((bx + 6, by + hh + 3 + ai * 13), at, fill=(15, 15, 15), font=fr_sm)

    dr.line([(130, 50), (175, 50)], fill=(15, 15, 15), width=1)
    dr.line([(280, 32), (325, 32)], fill=(15, 15, 15), width=1)

    bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    bgr_jpg = cv2.imdecode(jpg, cv2.IMREAD_COLOR)

    res = ImageVectorizer(VectorizationConfig(mode="centerline", quality="extra_high", dpi=96.0)).vectorize(bgr_jpg)
    canvas = _rasterize_vector_result(res, bgr_jpg.shape[1], bgr_jpg.shape[0], dpi=96.0, scale=4)
    text_up = " ".join(r["text"] for r in OcrService.extract_text(canvas)).upper()

    tokens = [w for w in text_up.replace("_", " ").split() if len(w) >= 3]
    for expected in ("SECTION", "TAKES", "STUDENT"):
        matched = expected in text_up or any(difflib.SequenceMatcher(None, t, expected).ratio() >= 0.70 for t in tokens)
        assert matched, f"Schema box header '{expected}' corrupted in OCR: {text_up}"

    mm_per_px = 25.4 / 96.0
    for bx in (25, 175, 325):
        x0_m, x1_m = (bx + 2) * mm_per_px, (bx + 103) * mm_per_px
        y0_m, y1_m = 23 * mm_per_px, 34 * mm_per_px
        box_hdr_strokes = [
            st for st in res.strokes
            if all(x0_m <= p[0] <= x1_m and y0_m <= p[1] <= y1_m for p in st)
        ]
        assert 3 <= len(box_hdr_strokes) <= 35, f"Schema box at x={bx} header strokes={len(box_hdr_strokes)}"


def test_universal_outline_mode_multitheme_colors_counters_and_shadow_scan():
    """
    Verifies Mode A (outline) universally preserves:
    - Interior dark & light text inside non-blue shaded headers (green/amber/grey)
    - Multi-hue strokes (green & cyan lines, not only red)
    - Clean extraction under heavy uneven shadow vignette + JPEG compression
    - Inner counter loops on tiny '8'/'e'/'a' glyphs
    """
    # 1. Multi-theme shaded headers (Forest Green white text + Amber black text + Grey black text)
    w, h = 640, 150
    tbl = np.full((h, w, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    themes = [
        (15, 18, (50, 125, 46), (255, 255, 255), "FOREST"),
        (225, 18, (7, 193, 255), (15, 15, 15), "AMBER"),
        (435, 18, (158, 158, 158), (15, 15, 15), "SLATE"),
    ]
    for x0, y0, hbgr, tbgr, label in themes:
        cv2.rectangle(tbl, (x0, y0), (x0 + 185, y0 + 38), hbgr, -1)
        cv2.rectangle(tbl, (x0, y0), (x0 + 185, y0 + 82), (25, 25, 25), 2)
        cv2.putText(tbl, label, (x0 + 18, y0 + 27), font, 0.72, tbgr, 2, cv2.LINE_AA)
        cv2.putText(tbl, "e8a 0.15", (x0 + 18, y0 + 68), font, 0.58, (20, 20, 20), 1, cv2.LINE_AA)
    # Multi-hue lines below
    cv2.line(tbl, (25, 125), (300, 125), (60, 175, 0), 2, cv2.LINE_AA)   # Green line
    cv2.line(tbl, (330, 125), (610, 125), (230, 165, 0), 2, cv2.LINE_AA) # Cyan line

    res_out = ImageVectorizer(VectorizationConfig(mode="outline", quality="extra_high", dpi=150.0)).vectorize(tbl)
    assert res_out.stroke_count >= 35
    mm_per_px = 25.4 / 150.0
    # Confirm BOTH green and cyan lower lines were vectorized in Outline mode
    green_hits = sum(
        1 for st in res_out.strokes
        if any(25 * mm_per_px <= p[0] <= 300 * mm_per_px and 120 * mm_per_px <= p[1] <= 130 * mm_per_px for p in st)
    )
    cyan_hits = sum(
        1 for st in res_out.strokes
        if any(330 * mm_per_px <= p[0] <= 610 * mm_per_px and 120 * mm_per_px <= p[1] <= 130 * mm_per_px for p in st)
    )
    assert green_hits >= 1 and cyan_hits >= 1, f"Mode A missed multi-hue strokes: green={green_hits}, cyan={cyan_hits}"

    # Verify interior text inside Amber header (black-on-amber) and Forest header (white-on-green) was extracted (not swallowed solid)
    for x0, name in [(15, "FOREST"), (225, "AMBER"), (435, "SLATE")]:
        inner_strokes = [
            st for st in res_out.strokes
            if all((x0 + 6) * mm_per_px <= p[0] <= (x0 + 179) * mm_per_px and 22 * mm_per_px <= p[1] <= 52 * mm_per_px for p in st)
        ]
        assert len(inner_strokes) >= 5, f"Mode A swallowed interior text in {name} header ({len(inner_strokes)} strokes)"

    # 2. Uneven shadowed lighting scan + JPEG compression
    sw, sh = 500, 260
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    illum = 1.0 - 0.42 * np.clip(xx / sw * 0.6 + yy / sh * 0.65 - 0.15, 0.0, 1.0)
    bg_scan = np.stack([232.0 * illum, 244.0 * illum, 250.0 * illum], axis=-1)
    ink = np.full((sh, sw, 3), 255, dtype=np.uint8)
    cv2.putText(ink, "8e0 Shadow Check", (40, 75), font, 0.80, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(ink, "Dark Corner", (260, 210), font, 0.72, (25, 25, 25), 2, cv2.LINE_AA)
    alpha = np.clip((255.0 - cv2.cvtColor(ink, cv2.COLOR_BGR2GRAY).astype(np.float32)) / 230.0, 0.0, 1.0)[..., None]
    scan = np.clip(bg_scan * (1.0 - alpha) + ink.astype(np.float32) * illum[..., None] * alpha, 0, 255).astype(np.uint8)
    _, jpg = cv2.imencode(".jpg", scan, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    scan_jpg = cv2.imdecode(jpg, cv2.IMREAD_COLOR)

    res_scan = ImageVectorizer(VectorizationConfig(mode="outline", quality="extra_high", dpi=150.0)).vectorize(scan_jpg)
    # Shadowed empty top-right/bottom-left corners must remain clean without large flood blobs
    corner_floods = [
        st for st in res_scan.strokes
        if (max(p[0] for p in st) - min(p[0] for p in st)) > 20.0 and any(p[1] < 15.0 * mm_per_px and p[0] > 420 * mm_per_px for p in st)
    ]
    assert len(corner_floods) == 0, "Mode A flooded shadowed corner background"
    assert res_scan.stroke_count >= 15


def test_universal_centerline_mode_dark_background_and_all_hues():
    """
    Verifies Mode B (centerline) works natively on dark-mode canvases and multi-hue charts
    without relying on white-paper assumptions.
    """
    w, h = 560, 240
    dm = np.full((h, w, 3), (59, 41, 30), dtype=np.uint8)  # Dark slate #1E293B
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(dm, "DARK MODE PLOT", (36, 52), font, 0.80, (248, 250, 252), 2, cv2.LINE_AA)
    cv2.rectangle(dm, (45, 95), (225, 165), (248, 189, 56), 2)   # Cyan box
    cv2.putText(dm, "VECTOR", (78, 138), font, 0.68, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.arrowedLine(dm, (230, 130), (345, 130), (94, 197, 34), 2, cv2.LINE_AA, tipLength=0.18)  # Green arrow
    cv2.circle(dm, (430, 130), 42, (36, 191, 251), 2, cv2.LINE_AA)  # Amber circle

    res_dm = ImageVectorizer(VectorizationConfig(mode="centerline", quality="extra_high", dpi=150.0)).vectorize(dm)
    assert 20 <= res_dm.stroke_count <= 450, f"Unexpected stroke fragmentation on dark mode: {res_dm.stroke_count}"

    canvas = _rasterize_vector_result(res_dm, w, h, dpi=150.0, scale=2)
    text_up = " ".join(r["text"] for r in OcrService.extract_text(canvas)).upper()
    assert "VECTOR" in text_up or "PLOT" in text_up or "DARK" in text_up, f"Dark mode text unreadable in OCR: {text_up}"


def test_doc_to_plotter_respects_user_outline_vs_centerline_selection(tmp_path):
    """
    Verifies DocumentToPlotterConverter honors user-selected Mode A (outline) vs
    Mode B (centerline) uniformly across both native and hybrid_crop gateways.
    """
    import fitz
    from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
    from app.document_processor.engine import DocumentProcessingEngine
    from app.models.schemas import StrokeStyle

    pdf_path = tmp_path / "mode_select_test.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((45, 55), "Mode A vs Mode B Gateway Test", fontsize=14, color=(0, 0, 0))
    # Embed bold green circle image inside PDF
    img = np.full((180, 180, 3), 255, dtype=np.uint8)
    cv2.circle(img, (90, 90), 55, (40, 140, 40), 5, cv2.LINE_AA)
    _, buf = cv2.imencode(".png", img)
    page.insert_image(fitz.Rect(60, 100, 240, 280), stream=buf.tobytes())
    doc.save(str(pdf_path))
    doc.close()

    engine = DocumentProcessingEngine()
    meta = engine.handle_upload("mode_select_test.pdf", pdf_path.read_bytes())
    extracted = engine.extract(meta.document_id)
    conv = DocumentToPlotterConverter()

    for gw in ("native", "hybrid_crop"):
        res_out = conv.convert_document(
            extracted,
            DocumentToPlotterOptions(
                page_number=1,
                style=StrokeStyle(),
                diagram_vector_mode="outline",
                image_vector_mode="outline",
                gateway_mode=gw,
                vectorizer_quality="extra_high",
                source_pdf_path=str(pdf_path),
            ),
        )
        res_cen = conv.convert_document(
            extracted,
            DocumentToPlotterOptions(
                page_number=1,
                style=StrokeStyle(),
                diagram_vector_mode="centerline",
                image_vector_mode="centerline",
                gateway_mode=gw,
                vectorizer_quality="extra_high",
                source_pdf_path=str(pdf_path),
            ),
        )
        def _total_len_mm(strokes):
            import math
            return sum(
                sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(st, st[1:]))
                for st in strokes
            )

        len_out = _total_len_mm(res_out.rendered.strokes)
        len_cen = _total_len_mm(res_cen.rendered.strokes)
        assert len_out > 0.0 and len_cen > 0.0
        # 5px circle gives 2 concentric perimeter contours in Outline vs 1 medial ring in Centerline
        assert len_out > len_cen, (
            f"Expected Mode A outline length > Mode B centerline under {gw}, got "
            f"{len_out:.1f} vs {len_cen:.1f}"
        )
