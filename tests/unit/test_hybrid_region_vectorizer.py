import io
import math
from pathlib import Path
import re
import numpy as np
import cv2
import pymupdf
from fastapi.testclient import TestClient

from app.main import app
from app.document_processor.engine import DocumentProcessingEngine
from app.document_processor.document_to_plotter import (
    DocumentToPlotterConverter,
    DocumentToPlotterOptions,
)
from app.document_processor.hybrid_region_vectorizer import HybridRegionVectorizer
from app.models.schemas import PageLayoutConfig


def _build_mixed_diagram_chart_pdf() -> bytes:
    """
    Creates a realistic 1-page Letter PDF containing:
    - Outer page frame (must stay native)
    - Body heading & paragraph prose (must stay native)
    - Thin horizontal underline (must stay native)
    - Composite ER diagram with interior text labels (must be hybrid-cropped & text deduplicated)
    - Embedded chart PNG raster with curved line & axes (must be hybrid-cropped)
    - Footer page number (must stay native)
    """
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Outer frame border (VEC_FRAME)
    page.draw_rect(pymupdf.Rect(24, 24, 588, 768), color=(0, 0, 0), width=1.0)

    # Top heading & prose (native)
    page.insert_text((68, 78), "1. Hybrid Architecture Verification", fontsize=14)
    page.insert_text((68, 104), "This prose paragraph must remain crisp native Hershey text.", fontsize=11)

    # Thin underline (1D rule -> native)
    page.draw_line((68, 112), (320, 112), color=(0, 0, 0), width=0.9)

    # Composite ER diagram (boxes + line + oval + interior labels)
    page.draw_rect(pymupdf.Rect(90, 165, 205, 215), color=(0, 0, 0), width=1.4)
    page.insert_text((118, 194), "Student", fontsize=11)
    page.draw_line((205, 190), (265, 190), color=(0, 0, 0), width=1.4)
    page.draw_oval(pymupdf.Rect(265, 165, 390, 215), color=(0, 0, 0), width=1.4)
    page.insert_text((296, 194), "Enrolls", fontsize=11)

    # Create a crisp synthetic chart PNG (white background, axes + sine curve)
    w_img, h_img = 420, 220
    chart = np.full((h_img, w_img, 3), 255, dtype=np.uint8)
    cv2.line(chart, (45, 25), (45, 185), (0, 0, 0), 2)
    cv2.line(chart, (45, 185), (390, 185), (0, 0, 0), 2)
    pts = []
    for x in range(50, 385, 3):
        t = (x - 50) / 335.0
        y = int(105 - 65 * math.sin(2.5 * math.pi * t))
        pts.append((x, y))
    for i in range(len(pts) - 1):
        cv2.line(chart, pts[i], pts[i + 1], (20, 40, 180), 3)
    ok, buf = cv2.imencode(".png", chart)
    assert ok
    page.insert_image(pymupdf.Rect(90, 280, 430, 460), stream=bytes(buf))

    # Footer below chart (native)
    page.insert_text((295, 742), "7", fontsize=10)
    return doc.tobytes()


def test_hybrid_crop_selects_only_diagram_and_chart_regions():
    pdf_bytes = _build_mixed_diagram_chart_pdf()
    engine = DocumentProcessingEngine()
    meta = engine.handle_upload("hybrid_test.pdf", pdf_bytes)
    try:
        idoc = engine.extract(meta.document_id)
        page = idoc.pages[0]

        a4_layout = PageLayoutConfig(
            page_width_mm=210.0,
            page_height_mm=297.0,
            margin_left_mm=8.0,
            margin_right_mm=8.0,
            margin_top_mm=8.0,
            margin_bottom_mm=8.0,
        )

        # Direct plan inspection
        plan = HybridRegionVectorizer(store=engine.store).prepare_plan(
            page=page,
            doc_id=meta.document_id,
            source_type="pdf",
            clean_elements=page.elements,
            global_scale=1.0,
            offset_x=0.0,
            offset_y=0.0,
            diagram_vector_mode="centerline",
            image_vector_mode="outline",
        )
        assert plan.enabled is True
        assert 2 <= len(plan.regions) <= 4
        assert 3.0 < plan.metrics["crop_area_pct"] < 45.0
        assert len(plan.strokes_mm) >= 15

        # Outer frame and outer body prose must NOT be suppressed
        for el in page.elements:
            diag_id = str(getattr(el, "diagram_id", "") or "")
            if diag_id.startswith("VEC_FRAME"):
                assert not plan.should_skip_element(el, "diagram")
            txt = str(getattr(el, "content", "") or "")
            if "Hybrid Architecture Verification" in txt or "native Hershey text" in txt:
                assert not plan.should_skip_element(el, getattr(el, "type", "paragraph"))

        # End-to-end converter with gateway_mode="hybrid_crop"
        converter = DocumentToPlotterConverter()
        opts_hybrid = DocumentToPlotterOptions(
            page_number=1,
            target_layout=a4_layout,
            auto_fit_bed=False,
            diagram_vector_mode="centerline",
            image_vector_mode="centerline",
            gateway_mode="hybrid_crop",
        )
        res_hybrid = converter.convert_document(idoc, options=opts_hybrid)
        assert res_hybrid.svg.width_mm == 210.0
        assert res_hybrid.svg.height_mm == 297.0
        assert res_hybrid.rendered.stroke_count >= 25
        assert len(res_hybrid.gcode.gcode) > 100
        assert any("Hybrid crop vectorized" in w for w in res_hybrid.warnings)

        # Plug-and-play Native toggle emits zero hybrid warnings and remains intact
        opts_native = DocumentToPlotterOptions(
            page_number=1,
            target_layout=a4_layout,
            auto_fit_bed=False,
            diagram_vector_mode="centerline",
            image_vector_mode="centerline",
            gateway_mode="native",
        )
        res_native = converter.convert_document(idoc, options=opts_native)
        assert res_native.svg.width_mm == 210.0
        assert res_native.svg.height_mm == 297.0
        assert not any("Hybrid crop vectorized" in w for w in res_native.warnings)
    finally:
        engine.store.delete_document(meta.document_id)


def test_hybrid_crop_skips_text_only_pages_without_raster_overhead():
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(20, 20, 575, 822), color=(0, 0, 0), width=1.0)
    page.insert_text((72, 100), "Pure Native Text Document", fontsize=14)
    page.insert_text((72, 130), "No embedded diagrams or raster images exist on this page.", fontsize=11)

    engine = DocumentProcessingEngine()
    meta = engine.handle_upload("text_only_hybrid.pdf", doc.tobytes())
    try:
        idoc = engine.extract(meta.document_id)
        plan = HybridRegionVectorizer(store=engine.store).prepare_plan(
            page=idoc.pages[0],
            doc_id=meta.document_id,
            source_type="pdf",
            clean_elements=idoc.pages[0].elements,
            global_scale=1.0,
            offset_x=0.0,
            offset_y=0.0,
        )
        assert plan.enabled is True
        assert plan.regions == []
        assert plan.strokes_mm == []
        assert plan.metrics["crop_regions"] == 0
        assert plan.metrics["crop_area_pct"] == 0.0
    finally:
        engine.store.delete_document(meta.document_id)


def test_api_accepts_gateway_mode_toggle():
    pdf_bytes = _build_mixed_diagram_chart_pdf()
    client = TestClient(app)
    up = client.post("/api/v1/documents/upload", files={"file": ("api_hybrid.pdf", io.BytesIO(pdf_bytes), "application/pdf")})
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
                    "auto_fit_bed": False,
                    "diagram_vector_mode": "centerline",
                    "image_vector_mode": "centerline",
                    "target_layout": {
                        "page_width_mm": 210.0,
                        "page_height_mm": 297.0,
                        "margin_top_mm": 8.0,
                        "margin_bottom_mm": 8.0,
                        "margin_left_mm": 8.0,
                        "margin_right_mm": 8.0,
                    },
                },
            )
            assert pl.status_code == 200
            data = pl.json()
            assert data["svg"]["width_mm"] == 210.0
            assert data["svg"]["height_mm"] == 297.0
            if mode == "hybrid_crop":
                assert any("Hybrid crop vectorized" in w for w in data["warnings"])
            else:
                assert not any("Hybrid crop vectorized" in w for w in data["warnings"])
    finally:
        DocumentProcessingEngine().store.delete_document(doc_id)


def test_frontend_hybrid_doc_engine_selector_defaults_to_native():
    root = Path(__file__).resolve().parents[2]
    html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (root / "frontend" / "app" / "studio.js").read_text(encoding="utf-8")

    assert 'for="docEngineGatewaySelect">Hybrid DOC Engine</label>' in html

    # Both Doc Engine tab selector and Plotter Studio selector default to native and expose hybrid_crop
    for select_id in ("docEngineGatewaySelect", "docGatewayModeSelect"):
        m = re.search(rf'<select id="{select_id}">(.*?)</select>', html, re.S)
        assert m is not None, f"Missing select #{select_id}"
        options_block = m.group(1)
        assert '<option value="native" selected>' in options_block
        assert '<option value="hybrid_crop">' in options_block
        assert '<option value="hybrid_crop" selected>' not in options_block

    assert "docEngineGatewaySelect" in js
    assert "this.docEngineGatewaySelect?.value || this.docGatewayModeSelect?.value || 'native'" in js
