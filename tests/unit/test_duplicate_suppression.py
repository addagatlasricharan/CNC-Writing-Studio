import pytest
from pathlib import Path
from app.models.document_schemas import (
    IntermediateDocument,
    DocumentMetadata,
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    TableElement,
    DiagramElement,
    ImageElement,
)
from app.document_processor.document_to_plotter import (
    DocumentToPlotterConverter,
    DocumentToPlotterOptions,
)
from app.document_processor.ocr_helper import OcrService
from app.models.schemas import MachineSettings

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def converter():
    return DocumentToPlotterConverter()


@pytest.fixture
def default_machine():
    return MachineSettings(
        profile_name="TestBed",
        work_area_x_max=300.0,
        work_area_y_max=220.0,
        feed_rate_draw=1800.0,
        feed_rate_travel=3000.0,
        pen_up_z=5.0,
        pen_down_z=0.0,
    )


def make_doc_metadata(doc_id: str) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=doc_id,
        filename=f"{doc_id}.pdf",
        source_type="pdf",
        file_size_bytes=2048,
        created_at="2026-11-01T00:00:00",
        page_count=1,
    )


def test_diagram_label_suppression_rho_ge_80(converter, default_machine):
    """
    Verifies that text labels whose bounding box is >= 80% contained within a diagram
    are suppressed from independent text rendering, preventing duplicate strokes.
    """
    diag_path = FIXTURES_DIR / "sample_diagram_only.png"
    # Diagram located from [20, 20] to [120, 100] (w=100, h=80 mm)
    diag = DiagramElement(
        id="d1",
        diagram_id="d1",
        file_path=str(diag_path),
        description="Circuit Diagram",
        bbox=[20.0, 20.0, 120.0, 100.0],
    )
    # Label 1: strictly inside the diagram [40, 40] to [80, 50] (rho = 1.0)
    label_inside = ParagraphElement(
        id="lbl1",
        content="Amplifier Stage 1",
        bbox=[40.0, 40.0, 80.0, 50.0],
    )
    # Label 2: 85% inside the diagram border [100, 40] to [123, 50]
    # width=23 mm, intersection width with [20,120] is 20 mm -> rho = 20/23 = 0.869 >= 0.80
    label_mostly_inside = ParagraphElement(
        id="lbl2",
        content="Output Pin",
        bbox=[100.0, 40.0, 123.0, 50.0],
    )
    # Standalone Caption: located BELOW diagram from [20, 110] to [100, 120] (rho = 0.0)
    caption_outside = ParagraphElement(
        id="cap1",
        content="Figure 1: Complete Operational Amplifier Circuit Schematic.",
        bbox=[20.0, 110.0, 100.0, 120.0],
    )

    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[diag, label_inside, label_mostly_inside, caption_outside],
    )
    doc = IntermediateDocument(
        document_id="DOC_DUP_LABEL_TEST",
        filename="diag_test.pdf",
        source_type="pdf",
        metadata=make_doc_metadata("DOC_DUP_LABEL_TEST"),
        pages=[page],
    )

    # Execute with duplicate suppression enabled (default)
    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine, suppress_duplicates=True)
    res = converter.convert_document(doc, opts)

    # Verification:
    # 1 diagram element converted
    assert res.element_counts["diagrams"] == 1
    # Exactly 1 paragraph rendered (the caption outside), while the 2 internal labels are suppressed
    assert res.element_counts["paragraphs"] == 1
    # Warnings indicate suppression of both internal labels
    assert any("Amplifier Stage 1" in w and "rho=" in w for w in res.warnings)
    assert any("Output Pin" in w and "rho=" in w for w in res.warnings)


def test_caption_outside_diagram_never_suppressed(converter, default_machine):
    """
    Verifies that captions and regular paragraphs outside diagrams are NEVER suppressed.
    """
    diag_path = FIXTURES_DIR / "sample_diagram_only.png"
    diag = DiagramElement(
        id="d1",
        diagram_id="d1",
        file_path=str(diag_path),
        bbox=[30.0, 30.0, 150.0, 120.0],
    )
    heading_above = HeadingElement(
        id="h1",
        content="Section 4: Control Wiring",
        level=1,
        bbox=[30.0, 10.0, 150.0, 25.0],
    )
    caption_below = ParagraphElement(
        id="p1",
        content="Figure 4.2: Stepper motor wiring and pin assignments.",
        bbox=[30.0, 125.0, 160.0, 135.0],
    )

    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[heading_above, diag, caption_below],
    )
    doc = IntermediateDocument(
        document_id="DOC_CAPTION_TEST",
        filename="caption.pdf",
        source_type="pdf",
        metadata=make_doc_metadata("DOC_CAPTION_TEST"),
        pages=[page],
    )

    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine, suppress_duplicates=True)
    res = converter.convert_document(doc, opts)

    # Heading and caption must both be preserved
    assert res.element_counts["headings"] == 1
    assert res.element_counts["diagrams"] == 1
    assert res.element_counts["paragraphs"] == 1


def test_duplicate_figure_suppression(converter, default_machine):
    """
    Verifies that identical duplicate figures rendered at the same location
    are deduplicated to avoid redundant vectorization passes.
    """
    diag_path = FIXTURES_DIR / "sample_diagram_only.png"
    diag1 = DiagramElement(
        id="d1",
        diagram_id="d1",
        file_path=str(diag_path),
        bbox=[30.0, 30.0, 100.0, 90.0],
    )
    # Duplicate figure at exact same coordinates
    diag2 = DiagramElement(
        id="d2",
        diagram_id="d2",
        file_path=str(diag_path),
        bbox=[30.2, 30.1, 100.1, 90.2],
    )

    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[diag1, diag2],
    )
    doc = IntermediateDocument(
        document_id="DOC_DUP_FIG_TEST",
        filename="dup_fig.pdf",
        source_type="pdf",
        metadata=make_doc_metadata("DOC_DUP_FIG_TEST"),
        pages=[page],
    )

    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine, suppress_duplicates=True)
    res = converter.convert_document(doc, opts)

    assert res.element_counts["diagrams"] == 1
    assert any("Suppressed redundant duplicate" in w for w in res.warnings)


def test_suppression_disabled_flag(converter, default_machine):
    """
    Verifies that setting suppress_duplicates=False keeps all elements without filtering.
    """
    diag_path = FIXTURES_DIR / "sample_diagram_only.png"
    diag = DiagramElement(
        id="d1",
        diagram_id="d1",
        file_path=str(diag_path),
        bbox=[20.0, 20.0, 120.0, 100.0],
    )
    label_inside = ParagraphElement(
        id="lbl1",
        content="Amplifier Stage 1",
        bbox=[40.0, 40.0, 80.0, 50.0],
    )

    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[diag, label_inside],
    )
    doc = IntermediateDocument(
        document_id="DOC_NO_SUPPRESS",
        filename="no_suppress.pdf",
        source_type="pdf",
        metadata=make_doc_metadata("DOC_NO_SUPPRESS"),
        pages=[page],
    )

    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine, suppress_duplicates=False)
    res = converter.convert_document(doc, opts)

    # When suppression is disabled, both diagram and paragraph are rendered
    assert res.element_counts["diagrams"] == 1
    assert res.element_counts["paragraphs"] == 1


def test_ocr_xy_cut_multi_column_sorting():
    """
    Verifies that OcrService.sort_reading_order correctly sorts a 2-column layout
    without line interleaving across the columns.
    """
    # 2 columns layout:
    # Left column: X from 10 to 80, lines at Y=10, Y=30, Y=50
    # Right column: X from 120 to 190, lines at Y=10, Y=30, Y=50
    items = [
        {"text": "R_Line_1", "confidence": 0.95, "bbox": [120.0, 10.0, 190.0, 25.0]},
        {"text": "L_Line_1", "confidence": 0.95, "bbox": [10.0, 10.0, 80.0, 25.0]},
        {"text": "R_Line_2", "confidence": 0.95, "bbox": [120.0, 30.0, 190.0, 45.0]},
        {"text": "L_Line_2", "confidence": 0.95, "bbox": [10.0, 30.0, 80.0, 45.0]},
        {"text": "R_Line_3", "confidence": 0.95, "bbox": [120.0, 50.0, 190.0, 65.0]},
        {"text": "L_Line_3", "confidence": 0.95, "bbox": [10.0, 50.0, 80.0, 65.0]},
    ]

    sorted_items = OcrService.sort_reading_order(items)
    ordered_texts = [it["text"] for it in sorted_items]

    # Must be all Left lines first, then all Right lines (NO interleaving)
    assert ordered_texts == [
        "L_Line_1",
        "L_Line_2",
        "L_Line_3",
        "R_Line_1",
        "R_Line_2",
        "R_Line_3",
    ]

