import pytest
from app.models.schemas import DocumentInput, PageLayoutConfig
from app.document_processor.processor import (
    DocumentProcessor,
    PageEnvelopeNegotiator,
    BoundaryClampedWordWrapper,
    STANDARD_PAPER_SIZES,
)

# ============================================================================
# 1. EXISTING BASELINE TESTS (PRESERVED)
# ============================================================================

def test_document_processor_wrapping():
    processor = DocumentProcessor()
    text = "The quick brown fox jumps over the lazy dog. A commercial grade CNC handwriting platform."
    doc_input = DocumentInput(
        text=text,
        layout=PageLayoutConfig(
            page_width_mm=100.0,
            page_height_mm=150.0,
            margin_left_mm=10.0,
            margin_right_mm=10.0,
            margin_top_mm=15.0,
            margin_bottom_mm=15.0,
        )
    )

    extracted = processor.process(doc_input, font_size_mm=4.0, line_spacing_mm=7.0)

    assert extracted.total_lines > 1
    assert extracted.word_count == 15
    assert extracted.lines[0].y_position_mm >= 15.0
    for line in extracted.lines:
        assert line.x_start_mm == 10.0
        assert line.x_end_mm <= 100.0

def test_document_processor_margin_validation():
    processor = DocumentProcessor()
    # Margins exceed page width
    doc_input = DocumentInput(
        text="Sample text",
        layout=PageLayoutConfig(
            page_width_mm=50.0,
            margin_left_mm=30.0,
            margin_right_mm=30.0,
        )
    )
    with pytest.raises(ValueError, match="Page margins are too wide"):
        processor.process(doc_input)

# ============================================================================
# 2. PROPORTIONAL PAGE-ENVELOPE NEGOTIATION TESTS
# ============================================================================

def test_envelope_negotiation_us_letter_to_a4():
    """
    US Letter (215.9 x 279.4 mm) into standard A4 (210.0 x 297.0 mm, 20mm margins).
    Usable A4 width = 170.0 mm.
    Letter width (215.9 mm) exceeds usable width, so uniform scale must downscale to fit.
    """
    negotiator = PageEnvelopeNegotiator()
    res = negotiator.negotiate(
        source_width_mm=215.9,
        source_height_mm=279.4,
        target_layout=PageLayoutConfig(
            page_width_mm=210.0,
            page_height_mm=297.0,
            margin_left_mm=20.0,
            margin_right_mm=20.0,
            margin_top_mm=20.0,
            margin_bottom_mm=20.0,
        ),
    )

    # Scale factor must be uniform (sx = sy) and fit within usable width
    usable_w = res.layout.page_width_mm - res.layout.margin_left_mm - res.layout.margin_right_mm
    usable_h = res.layout.page_height_mm - res.layout.margin_top_mm - res.layout.margin_bottom_mm

    assert res.scale_factor < 1.0
    assert abs(res.content_width_mm - usable_w) < 1e-3
    assert res.content_height_mm <= usable_h + 1e-3

    # Aspect ratio must be preserved exactly
    src_ar = 215.9 / 279.4
    fitted_ar = res.content_width_mm / res.content_height_mm
    assert abs(fitted_ar - src_ar) < 1e-4

    # Margins must be symmetric and clamp within target page
    assert res.layout.margin_left_mm >= 20.0
    assert res.layout.margin_right_mm >= 20.0
    assert abs(res.layout.margin_left_mm - res.layout.margin_right_mm) < 1e-3
    assert round(res.layout.margin_left_mm + res.content_width_mm + res.layout.margin_right_mm, 2) == 210.0

def test_envelope_negotiation_auto_orientation():
    """
    Landscape source (297.0 x 210.0 mm) into Portrait target (210.0 x 297.0 mm).
    Auto-orient must detect orientation mismatch and rotate target page to landscape.
    """
    negotiator = PageEnvelopeNegotiator()
    res = negotiator.negotiate(
        source_width_mm=297.0,
        source_height_mm=210.0,
        auto_orient=True,
    )

    assert res.is_orientation_rotated is True
    assert res.layout.page_width_mm == 297.0
    assert res.layout.page_height_mm == 210.0

    # Auto-orient = False must retain portrait orientation and scale down uniformly
    res_no_rot = negotiator.negotiate(
        source_width_mm=297.0,
        source_height_mm=210.0,
        auto_orient=False,
    )
    assert res_no_rot.is_orientation_rotated is False
    assert res_no_rot.layout.page_width_mm == 210.0
    assert res_no_rot.layout.page_height_mm == 297.0
    assert res_no_rot.scale_factor < 1.0

def test_envelope_negotiation_contain_vs_fit():
    """
    A5 document (148.0 x 210.0 mm) into A4 envelope (210.0 x 297.0 mm with 20mm margins).
    Usable width = 170.0 mm, usable height = 257.0 mm.
    In 'contain' mode: content already fits, so scale_factor == 1.0 (no arbitrary stretching).
    In 'fit' mode: content scales up uniformly to maximize usable envelope.
    """
    negotiator = PageEnvelopeNegotiator()

    res_contain = negotiator.negotiate(148.0, 210.0, fit_mode="contain")
    assert res_contain.scale_factor == 1.0
    assert res_contain.content_width_mm == 148.0
    assert res_contain.content_height_mm == 210.0

    res_fit = negotiator.negotiate(148.0, 210.0, fit_mode="fit")
    assert res_fit.scale_factor > 1.0
    assert abs((res_fit.content_width_mm / res_fit.content_height_mm) - (148.0 / 210.0)) < 1e-4

def test_envelope_negotiation_bed_bounds():
    """
    Target page orientation rotation must respect machine bed limits if specified.
    """
    negotiator = PageEnvelopeNegotiator()
    # Bed only 250 mm wide, target height 297 mm -> rotation should be prevented
    res = negotiator.negotiate(
        source_width_mm=297.0,
        source_height_mm=210.0,
        bed_width_mm=250.0,
        bed_height_mm=300.0,
        auto_orient=True,
    )
    assert res.is_orientation_rotated is False
    assert res.layout.page_width_mm <= 250.0

# ============================================================================
# 3. BOUNDARY-CLAMPED GREEDY WORD WRAPPING TESTS
# ============================================================================

def test_boundary_clamped_wrapping_oversized_words():
    """
    Words longer than the usable line width must be safely chunked
    so that no line ever overflows the right margin boundary.
    """
    wrapper = BoundaryClampedWordWrapper()
    layout = PageLayoutConfig(
        page_width_mm=80.0,
        page_height_mm=120.0,
        margin_left_mm=10.0,
        margin_right_mm=10.0,
        margin_top_mm=10.0,
        margin_bottom_mm=10.0,
    )
    # Usable width = 60.0 mm
    long_word = "SUPERCALIFRAGILISTICEXPIALIDOCIOUSANDEXTREMELYLONGCALLIGRAPHYTOKEN"
    text = f"Intro prefix {long_word} trailing suffix."

    lines = wrapper.wrap(text, layout, font_size_mm=4.0, line_spacing_mm=7.0)

    assert len(lines) >= 3
    max_permitted_x = layout.page_width_mm - layout.margin_right_mm  # 70.0 mm

    for line in lines:
        assert line.x_start_mm == 10.0
        assert line.x_end_mm <= max_permitted_x + 1e-4, f"Line overflowed: {line.x_end_mm} > {max_permitted_x}"

def test_boundary_clamped_wrapping_narrow_page():
    """
    Very narrow page dimensions (e.g. 30mm page width with 5mm margins -> 20mm usable).
    All lines must strictly remain clamped within 5.0 mm .. 25.0 mm.
    """
    wrapper = BoundaryClampedWordWrapper()
    layout = PageLayoutConfig(
        page_width_mm=30.0,
        page_height_mm=80.0,
        margin_left_mm=5.0,
        margin_right_mm=5.0,
        margin_top_mm=5.0,
        margin_bottom_mm=5.0,
    )
    text = "Short words wrapped on an ultra narrow receipt page."

    lines = wrapper.wrap(text, layout, font_size_mm=3.0, line_spacing_mm=5.0)

    assert len(lines) >= 6
    for line in lines:
        assert line.x_start_mm == 5.0
        assert line.x_end_mm <= 25.0 + 1e-4

def test_boundary_clamped_wrapping_empty_and_whitespace():
    """
    Empty strings, pure whitespace, and multi-line paragraphs.
    """
    wrapper = BoundaryClampedWordWrapper()
    layout = PageLayoutConfig()

    assert wrapper.wrap("", layout) == []
    assert wrapper.wrap("   \n\n   \n   ", layout) == []

    multi_para = "First paragraph line.\n\nSecond paragraph line after blank."
    lines = wrapper.wrap(multi_para, layout, font_size_mm=4.5, line_spacing_mm=8.0)
    assert len(lines) == 2
    # Second line y-position must account for paragraph break spacing
    assert lines[1].y_position_mm > lines[0].y_position_mm + 8.0

def test_boundary_clamped_wrapping_preserves_word_order():
    """
    Word order and sequential integrity must be strictly maintained.
    """
    wrapper = BoundaryClampedWordWrapper()
    layout = PageLayoutConfig(page_width_mm=100.0, margin_left_mm=10.0, margin_right_mm=10.0)
    words = [f"word_{i:02d}" for i in range(25)]
    text = " ".join(words)

    lines = wrapper.wrap(text, layout, font_size_mm=4.0, line_spacing_mm=7.0)

    extracted_words = []
    for line in lines:
        extracted_words.extend(line.text.split())

    assert extracted_words == words

def test_document_processor_envelope_api_integration():
    """
    Validates DocumentProcessor.negotiate_envelope convenience method.
    """
    proc = DocumentProcessor()
    res = proc.negotiate_envelope(source_width_mm=215.9, source_height_mm=279.4)
    assert res.scale_factor < 1.0
    assert res.layout.page_width_mm == 210.0
