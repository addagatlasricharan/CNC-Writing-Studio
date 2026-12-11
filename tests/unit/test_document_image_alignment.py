import pytest
import numpy as np
import cv2
from pathlib import Path

from app.document_processor.ocr_helper import OcrService
from app.document_processor.image_parser import ImageParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.models.document_schemas import (
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    DiagramElement,
)

def test_punctuation_spacing_and_compound_word_segmentation():
    """Verify comma/semicolon spacing and compound word segmentation."""
    raw = "Keeppunctuation,numbers,andsymbolsexactlyasshown."
    restored = OcrService.restore_word_spaces(raw)
    assert restored == "Keep punctuation, numbers, and symbols exactly as shown."

def test_ocr_typo_normalization():
    """Verify OCR normalization fixes typical character/number errors."""
    t1 = "Expected: ocR text is editable; the workflow diagram remains a separate graphic object."
    n1 = OcrService.normalize_text(t1)
    assert "OCR" in n1
    assert "ocR" not in n1

    t2 = "Unicode check: rupee Rs 5o0, plus-minus +/- , degree 45 degrees."
    n2 = OcrService.normalize_text(t2)
    assert "500" in n2
    assert "5o0" not in n2
    assert "±" in n2

    t3 = "Reference code: CNC-2026-047 I Quantity: 125 I Length: 210.5 mm"
    n3 = OcrService.normalize_text(t3)
    assert "|" in n3

def test_detect_graphics_filters_page_borders_and_divider_lines():
    """Verify detect_graphics rejects full-page decorative border and horizontal divider rules."""
    img = np.full((768, 1024, 3), 255, dtype=np.uint8)

    # 1. Outer rounded card border (981x725 px, area > 90%)
    cv2.rectangle(img, (22, 22), (1003, 747), (50, 50, 50), 2)

    # 2. Thin horizontal divider line under header (917x3 px)
    cv2.line(img, (54, 130), (971, 130), (50, 50, 50), 2)

    # 3. Section 3 technical workflow diagram box (917x187 px, area ~21%)
    cv2.rectangle(img, (54, 505), (971, 692), (50, 50, 50), 2)
    # Inner boxes
    cv2.rectangle(img, (95, 582), (276, 651), (50, 50, 50), 2)
    cv2.rectangle(img, (415, 582), (596, 651), (50, 50, 50), 2)
    cv2.rectangle(img, (735, 582), (916, 651), (50, 50, 50), 2)

    parser = ImageParser()
    has_diagram, diag_bbox, is_photo = parser.detect_graphics(img, [])

    assert has_diagram is True
    assert is_photo is False
    assert diag_bbox is not None
    # Must NOT be the full image border
    assert diag_bbox[0] >= 50
    assert diag_bbox[1] >= 490
    assert diag_bbox[2] <= 980
    assert diag_bbox[3] <= 700
    diag_w = diag_bbox[2] - diag_bbox[0]
    diag_h = diag_bbox[3] - diag_bbox[1]
    area_ratio = (diag_w * diag_h) / (768 * 1024)
    assert area_ratio < 0.35  # Localized diagram, not whole page

def test_clean_diagram_text_not_suppressed():
    """Verify that text elements inside a cleaned diagram are preserved for editable plotting."""
    conv = DocumentToPlotterConverter()

    # Create a page with a cleaned diagram and text elements inside it
    diag = DiagramElement(
        type="diagram",
        diagram_id="DIAG_1",
        file_path="assets/diagram_clean.png",
        width_mm=100.0,
        height_mm=40.0,
        bbox=[50.0, 100.0, 150.0, 140.0],
        vector_strokes=[[ (50.0, 100.0), (150.0, 100.0), (150.0, 140.0), (50.0, 140.0), (50.0, 100.0) ]],
    )
    t1 = HeadingElement(
        type="heading",
        content="DOCUMENT",
        level=2,
        bbox=[60.0, 110.0, 80.0, 120.0],
    )
    t2 = HeadingElement(
        type="heading",
        content="PLOTTER",
        level=2,
        bbox=[120.0, 110.0, 140.0, 120.0],
    )

    page = DocumentPage(
        page_number=1,
        width_pt=500.0,
        height_pt=700.0,
        width_mm=210.0,
        height_mm=297.0,
        elements=[diag, t1, t2],
        has_scanned_content=False,
    )

    opts = DocumentToPlotterOptions(suppress_duplicates=True)
    clean_elements = conv._deduplicate_and_filter_elements(page.elements, page, "pdf", [], options=opts)

    # Both text elements inside the clean diagram must be preserved
    elem_texts = [getattr(e, "content", "") for e in clean_elements]
    assert "DOCUMENT" in elem_texts
    assert "PLOTTER" in elem_texts

