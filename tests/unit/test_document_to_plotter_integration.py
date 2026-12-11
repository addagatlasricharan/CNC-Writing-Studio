import pytest
from pathlib import Path
from app.models.document_schemas import (
    IntermediateDocument,
    DocumentMetadata,
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    ListElement,
    TableElement,
    EquationElement,
    DiagramElement,
    ImageElement,
)
from app.document_processor.document_to_plotter import (
    DocumentToPlotterConverter,
    DocumentToPlotterOptions,
    DocumentToPlotterResponse,
)
from app.document_processor.engine import DocumentProcessingEngine
from app.models.schemas import MachineSettings

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def converter():
    return DocumentToPlotterConverter()


@pytest.fixture
def doc_engine():
    return DocumentProcessingEngine()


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


def make_dummy_metadata(doc_id: str, filename: str, source_type: str = "pdf") -> DocumentMetadata:
    return DocumentMetadata(
        document_id=doc_id,
        filename=filename,
        source_type=source_type,
        file_size_bytes=1024,
        created_at="2026-11-01T00:00:00",
        page_count=1,
    )


# ============================================================================
# 1. Plain TXT Document Integration
# ============================================================================
def test_txt_document_to_plotter(doc_engine, converter, default_machine):
    txt_path = FIXTURES_DIR / "sample.txt"
    with open(txt_path, "rb") as f:
        meta = doc_engine.handle_upload("sample.txt", f.read())

    int_doc = doc_engine.extract(meta.document_id)
    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(int_doc, opts)

    assert isinstance(res, DocumentToPlotterResponse)
    assert res.source_type == "txt"
    assert res.rendered.stroke_count > 500
    assert res.element_counts["headings"] >= 1
    assert res.element_counts["paragraphs"] >= 1
    assert "<svg" in res.svg.svg_content
    assert "G1" in res.gcode.gcode
    assert len(res.simulation.segments) > 1000
    # Strict bed limits
    assert 0.0 <= res.rendered.bounds.x_max <= 300.0
    assert 0.0 <= res.rendered.bounds.y_max <= 220.0


# ============================================================================
# 2. Word DOCX Document Integration (Headings, Paragraphs, Lists, Tables)
# ============================================================================
def test_docx_document_to_plotter(doc_engine, converter, default_machine):
    docx_path = FIXTURES_DIR / "sample.docx"
    with open(docx_path, "rb") as f:
        meta = doc_engine.handle_upload("sample.docx", f.read())

    int_doc = doc_engine.extract(meta.document_id)
    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(int_doc, opts)

    assert res.source_type == "docx"
    assert res.element_counts["tables"] >= 1
    assert res.element_counts["lists"] >= 1
    assert res.rendered.stroke_count > 600
    assert res.rendered.bounds.x_max <= 300.0
    assert res.rendered.bounds.y_max <= 220.0
    assert res.simulation.total_time_seconds > 0.0


# ============================================================================
# 3. Multi-Page Document Integration & Page Navigation
# ============================================================================
def test_multipage_pdf_page_selection(doc_engine, converter, default_machine):
    pdf_path = FIXTURES_DIR / "multi_page_table.pdf"
    with open(pdf_path, "rb") as f:
        meta = doc_engine.handle_upload("multi_page_table.pdf", f.read())

    int_doc = doc_engine.extract(meta.document_id)
    assert len(int_doc.pages) >= 2

    # Plot Page 1
    opts_p1 = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res_p1 = converter.convert_document(int_doc, opts_p1)
    assert res_p1.page_number == 1
    assert res_p1.total_pages == len(int_doc.pages)
    assert res_p1.rendered.stroke_count > 50

    # Plot Page 2
    opts_p2 = DocumentToPlotterOptions(page_number=2, machine=default_machine)
    res_p2 = converter.convert_document(int_doc, opts_p2)
    assert res_p2.page_number == 2
    assert res_p2.rendered.stroke_count > 50
    assert res_p2.rendered.bounds.x_max <= 300.0
    assert res_p2.rendered.bounds.y_max <= 220.0


# ============================================================================
# 4. Scanned Image Document Integration (OCR + Diagram Vectorization)
# ============================================================================
def test_scanned_image_to_plotter(doc_engine, converter, default_machine):
    img_path = FIXTURES_DIR / "sample_scanned.png"
    with open(img_path, "rb") as f:
        meta = doc_engine.handle_upload("sample_scanned.png", f.read())

    int_doc = doc_engine.extract(meta.document_id)
    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(int_doc, opts)

    assert res.source_type == "image"
    assert res.rendered.stroke_count > 150
    assert res.element_counts["diagrams"] >= 1 or res.element_counts["images"] >= 1
    # Verify zero embedded raster (<image) in SVG output
    assert "<image" not in res.svg.svg_content
    assert 0.0 <= res.rendered.bounds.x_max <= 300.0
    assert 0.0 <= res.rendered.bounds.y_max <= 220.0


# ============================================================================
# 5. Pure Text Document with Hierarchy & Formatting
# ============================================================================
def test_pure_text_hierarchy_scaling(converter, default_machine):
    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[
            HeadingElement(id="h1", content="Main Project Title", level=1),
            HeadingElement(id="h2", content="Subsystem Architecture", level=2),
            ParagraphElement(id="p1", content="This paragraph describes the overall architecture of the single-stroke vector conversion pipeline."),
            ListElement(id="l1", list_type="bullet", items=["First architectural subsystem", "Second hardware controller"]),
        ]
    )
    doc_id = "DOC_HIERARCHY"
    doc = IntermediateDocument(
        document_id=doc_id,
        filename="hierarchy.txt",
        source_type="txt",
        metadata=make_dummy_metadata(doc_id, "hierarchy.txt", "txt"),
        pages=[page],
    )

    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(doc, opts)

    assert res.element_counts["headings"] == 2
    assert res.element_counts["paragraphs"] == 1
    assert res.element_counts["lists"] == 1
    assert res.rendered.stroke_count > 150
    assert res.rendered.bounds.x_max <= 300.0
    assert res.rendered.bounds.y_max <= 220.0


# ============================================================================
# 6. Diagram-Only Document Integration (Centerline & Outline Modes)
# ============================================================================
def test_diagram_document_modes(converter, default_machine):
    diag_path = FIXTURES_DIR / "sample_diagram_only.png"
    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[
            HeadingElement(id="h1", content="System Schematic", level=1),
            DiagramElement(diagram_id="d1", file_path=str(diag_path), description="Circuit Block Diagram"),
        ]
    )
    doc_id = "DOC_DIAGRAM"
    doc = IntermediateDocument(
        document_id=doc_id,
        filename="diagram.png",
        source_type="image",
        metadata=make_dummy_metadata(doc_id, "diagram.png", "image"),
        pages=[page],
    )

    # Test Centerline mode
    opts_centerline = DocumentToPlotterOptions(
        page_number=1,
        machine=default_machine,
        diagram_vector_mode="centerline",
    )
    res_cl = converter.convert_document(doc, opts_centerline)
    assert res_cl.element_counts["diagrams"] == 1
    assert res_cl.rendered.stroke_count > 20
    assert "<image" not in res_cl.svg.svg_content

    # Test Outline mode
    opts_outline = DocumentToPlotterOptions(
        page_number=1,
        machine=default_machine,
        diagram_vector_mode="outline",
    )
    res_ol = converter.convert_document(doc, opts_outline)
    assert res_ol.rendered.stroke_count > 20


# ============================================================================
# 7. Document with Table & Mathematical Equations
# ============================================================================
def test_table_and_math_equations(converter, default_machine):
    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[
            HeadingElement(id="h1", content="Mechanical Equations & Specifications", level=1),
            EquationElement(content="F = m * a <= F_max"),
            EquationElement(content="v(t) = v_0 + a * t ± delta"),
            TableElement(
                id="tbl1",
                headers=["Parameter", "Formula", "Value"],
                rows=[
                    ["Mass", "m = rho * V", "2.5 kg"],
                    ["Acceleration", "a = dv / dt", "1.2 m/s^2"],
                    ["Force", "F = m * a", "3.0 N"],
                ],
            ),
        ]
    )
    doc_id = "DOC_MATH"
    doc = IntermediateDocument(
        document_id=doc_id,
        filename="math_specs.docx",
        source_type="docx",
        metadata=make_dummy_metadata(doc_id, "math_specs.docx", "docx"),
        pages=[page],
    )

    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(doc, opts)

    assert res.element_counts["equations"] == 2
    assert res.element_counts["tables"] == 1
    assert res.rendered.stroke_count > 100
    assert res.rendered.bounds.x_max <= 300.0
    assert res.rendered.bounds.y_max <= 220.0
    # G-code and simulation validity
    assert len(res.gcode.gcode.splitlines()) > 500
    assert len(res.simulation.segments) > 200


# ============================================================================
# 8. Complex Technical Document (Mixed Headings, Paragraphs, Lists, Tables, Diagrams, Math)
# ============================================================================
def test_complex_technical_document_integration(converter, default_machine):
    diag_path = FIXTURES_DIR / "sample_diagram_only.png"
    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[
            HeadingElement(id="h1", content="CNC Machine Control Specifications", level=1),
            ParagraphElement(id="p1", content="The following specification defines the kinematic limits and vector stroke generation criteria for FluidNC ESP32 drawing machines."),
            HeadingElement(id="h2", content="1. Kinematic Velocity Model", level=2),
            EquationElement(content="v_max = sqrt(2 * a * s)"),
            HeadingElement(id="h2_2", content="2. Subsystem Components", level=2),
            ListElement(id="l1", list_type="bullet", items=["ESP32 Controller", "TMC2209 Stepper Drivers", "CoreXY Gantry"]),
            HeadingElement(id="h2_3", content="3. Control Topology Diagram", level=2),
            DiagramElement(diagram_id="d1", file_path=str(diag_path), description="FluidNC Architecture"),
            HeadingElement(id="h2_4", content="4. Performance Metrics", level=2),
            TableElement(
                id="t1",
                headers=["Metric", "Target", "Status"],
                rows=[
                    ["Resolution", "0.01 mm", "Passed"],
                    ["Travel Speed", "3000 mm/min", "Verified"],
                    ["Draw Speed", "1800 mm/min", "Verified"],
                ],
            ),
        ]
    )
    doc_id = "DOC_COMPLEX"
    doc = IntermediateDocument(
        document_id=doc_id,
        filename="technical_spec.pdf",
        source_type="pdf",
        metadata=make_dummy_metadata(doc_id, "technical_spec.pdf", "pdf"),
        pages=[page],
    )

    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(doc, opts)

    assert res.element_counts["headings"] == 5
    assert res.element_counts["paragraphs"] == 1
    assert res.element_counts["equations"] == 1
    assert res.element_counts["lists"] == 1
    assert res.element_counts["diagrams"] == 1
    assert res.element_counts["tables"] == 1

    # Absolute Bed Safety: all points within [0, 300] x [0, 220]
    assert 0.0 <= res.rendered.bounds.x_min
    assert res.rendered.bounds.x_max <= 300.0
    assert 0.0 <= res.rendered.bounds.y_min
    assert res.rendered.bounds.y_max <= 220.0

    # Ensure zero raster graphics in SVG
    assert "<image" not in res.svg.svg_content

    # Complete toolpath simulation
    assert len(res.simulation.segments) > 2000
    assert res.simulation.total_draw_distance_mm > 0.0
    assert res.simulation.total_rapid_distance_mm > 0.0


# ============================================================================
# 9. Duplicate Content & Table Text Suppression (DUPLICATE-01)
# ============================================================================
def test_duplicate_and_table_text_suppression(converter, default_machine):
    """
    Verifies that text elements overlapping with a table are deduplicated and suppressed
    from being rendered twice (once inside table grid, once as floating text).
    """
    tbl = TableElement(
        id="tbl_dup",
        headers=["Param", "Val"],
        rows=[["Speed", "1800 mm/min"], ["Power", "12 V"]],
        bbox=[20.0, 30.0, 100.0, 60.0],
    )
    # Duplicate paragraph whose center lies inside the table bbox
    dup_p = ParagraphElement(id="p_dup", content="1800 mm/min", bbox=[55.0, 40.0, 95.0, 48.0])
    # Independent paragraph outside table
    outside_p = ParagraphElement(id="p_out", content="Calibration status: OK", bbox=[20.0, 75.0, 120.0, 85.0])

    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[tbl, dup_p, outside_p],
    )
    doc_id = "DOC_DUP_TEST"
    doc = IntermediateDocument(
        document_id=doc_id,
        filename="table_dup.pdf",
        source_type="pdf",
        metadata=make_dummy_metadata(doc_id, "table_dup.pdf", "pdf"),
        pages=[page],
    )

    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(doc, opts)

    # Paragraph count should be exactly 1 (the outside one), NOT 2
    assert res.element_counts["tables"] == 1
    assert res.element_counts["paragraphs"] == 1


# ============================================================================
# 10. Word Spacing & Text Reconstruction (TEXT-SPACE-01)
# ============================================================================
def test_word_spacing_and_text_reconstruction_scenarios(doc_engine, converter, default_machine):
    """
    Tests word boundary preservation across single spaces, multiple spaces,
    adjacent punctuation, numbers/units, mixed case, and compound words.
    """
    from app.document_processor.ocr_helper import OcrService

    # 1. OCR compound segmentation
    assert OcrService.restore_word_spaces("DOCUMENTSCANSAMPLE") == "DOCUMENT SCAN SAMPLE"
    assert OcrService.restore_word_spaces("Extracttext linesaccurately") == "Extract text lines accurately"
    assert OcrService.restore_word_spaces("GantrySchematic (Diagram)") == "Gantry Schematic (Diagram)"
    assert OcrService.restore_word_spaces("Travel speed 3000mm/min with 2.5kg payload") == "Travel speed 3000 mm/min with 2.5 kg payload"

    # 2. End-to-end scanned image word spacing
    img_path = FIXTURES_DIR / "sample_scanned.png"
    with open(img_path, "rb") as f:
        meta = doc_engine.handle_upload("sample_scanned.png", f.read())

    int_doc = doc_engine.extract(meta.document_id)
    all_texts = [getattr(el, "content", "") for el in int_doc.pages[0].elements if hasattr(el, "content")]

    assert "DOCUMENT SCAN SAMPLE" in all_texts
    assert "Extract text lines accurately" in all_texts
    assert "Gantry Schematic (Diagram)" in all_texts


# ============================================================================
# 11. True 2D Layout Preservation (LAYOUT-01)
# ============================================================================
def test_true_2d_layout_preservation(doc_engine, converter, default_machine):
    """
    Verifies that a multi-column or diagram+text layout preserves its 2D spatial arrangement
    and does not collapse into a single vertical stack at margin_left_mm.
    """
    img_path = FIXTURES_DIR / "sample_scanned.png"
    with open(img_path, "rb") as f:
        meta = doc_engine.handle_upload("sample_scanned.png", f.read())

    int_doc = doc_engine.extract(meta.document_id)
    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(int_doc, opts)

    # In sample_scanned.png:
    # Diagram is on the left (X bounds roughly 70 to 115 mm)
    # Text column is on the right (X bounds roughly 120 to 204 mm)
    strokes = res.rendered.strokes
    min_x = min(pt[0] for s in strokes for pt in s)
    max_x = max(pt[0] for s in strokes for pt in s)

    # Span must be substantial across the bed (> 100 mm)
    assert (max_x - min_x) > 100.0
    assert min_x < 85.0   # Left element (diagram)
    assert max_x > 180.0  # Right element (text lines)


# ============================================================================
# 12. Mathematical Symbols & Engineering Formulas (FORMULA-01)
# ============================================================================
def test_mathematical_formulas_and_symbols(converter, default_machine):
    """
    Verifies native single-stroke glyph rendering for superscripts, subscripts,
    Greek symbols, operators, and calculus notation with zero question mark fallbacks.
    """
    page = DocumentPage(
        page_number=1,
        width_mm=210.0,
        height_mm=297.0,
        elements=[
            HeadingElement(id="h1", content="Applied Physics & Engineering", level=1),
            EquationElement(content="E = m * c²"),
            EquationElement(content="2H₂ + O₂ → 2H₂O"),
            EquationElement(content="f(x) = √x ± Δx"),
            EquationElement(content="lim (x → ∞) [1/x] = 0"),
            EquationElement(content="σ ≤ σ_max ≠ 0 ≈ π"),
        ],
    )
    doc_id = "DOC_MATH_FORMULA"
    doc = IntermediateDocument(
        document_id=doc_id,
        filename="physics.docx",
        source_type="docx",
        metadata=make_dummy_metadata(doc_id, "physics.docx", "docx"),
        pages=[page],
    )

    opts = DocumentToPlotterOptions(page_number=1, machine=default_machine)
    res = converter.convert_document(doc, opts)

    assert res.element_counts["equations"] == 5
    assert res.rendered.stroke_count > 100
    assert res.rendered.bounds.x_max <= 300.0
    assert res.rendered.bounds.y_max <= 220.0
    assert "<image" not in res.svg.svg_content

