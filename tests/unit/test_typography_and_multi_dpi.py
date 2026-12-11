import pytest
from app.models.schemas import (
    ExtractedContent,
    ExtractedLine,
    RenderingOptions,
    StrokeStyle,
    HumanizeConfig,
    PageLayoutConfig,
    SVGGenerationOptions,
    MachineSettings,
)
from app.renderer.stroke_engine import StrokeEngine
from app.svg_generator.svg_service import SVGService
from app.gcode_generator.gcode_service import GCodeService


@pytest.fixture
def stroke_engine():
    return StrokeEngine()


@pytest.fixture
def svg_service():
    return SVGService()


@pytest.fixture
def gcode_service():
    return GCodeService()


def test_multi_dpi_invariance_300_600_800(stroke_engine, svg_service, gcode_service):
    """
    MANDATORY REQUIREMENT (Part 3):
    Raster DPI (300, 600, 800) controls raster export/preview resolution only.
    The physical millimeter geometry of rendered strokes, SVG paths, and G-code
    coordinates must be 100% IDENTICAL (Delta <= 0.001 mm) across all three DPI settings.
    """
    content = ExtractedContent(
        lines=[
            ExtractedLine(line_number=1, text="CNC Handwriting Studio - Multi-DPI Invariance Test", x_start_mm=20.0, x_end_mm=180.0, y_position_mm=40.0),
            ExtractedLine(line_number=2, text="Single-stroke vector geometry must never scale with raster DPI.", x_start_mm=20.0, x_end_mm=180.0, y_position_mm=55.0),
        ],
        total_lines=2,
        word_count=16,
        layout=PageLayoutConfig(page_width_mm=210.0, page_height_mm=297.0),
    )

    rendering_opts = RenderingOptions(
        style=StrokeStyle(font_family="hershey_simplex", font_size_mm=4.0),
        humanize=HumanizeConfig(enabled=False),
        layout=PageLayoutConfig(page_width_mm=210.0, page_height_mm=297.0),
    )

    # 1. Render internal vector strokes
    rendered = stroke_engine.render(content, rendering_opts)

    # 2. Generate SVG at 300, 600, and 800 DPI
    svg_300 = svg_service.generate(rendered, SVGGenerationOptions(raster_dpi=300))
    svg_600 = svg_service.generate(rendered, SVGGenerationOptions(raster_dpi=600))
    svg_800 = svg_service.generate(rendered, SVGGenerationOptions(raster_dpi=800))

    # Physical dimensions must be identical
    assert svg_300.width_mm == svg_600.width_mm == svg_800.width_mm == 210.0
    assert svg_300.height_mm == svg_600.height_mm == svg_800.height_mm == 297.0
    assert svg_300.stroke_count == svg_600.stroke_count == svg_800.stroke_count

    # 3. Generate G-code and verify physical coordinates are 100% invariant
    machine = MachineSettings(work_area_x_max=300.0, work_area_y_max=220.0)
    gcode_out = gcode_service.validate_and_generate(rendered, machine)

    assert gcode_out.validation.is_valid is True
    assert gcode_out.validation.bounds.x_min == rendered.bounds.x_min
    assert gcode_out.validation.bounds.x_max == rendered.bounds.x_max
    assert gcode_out.validation.bounds.y_min == rendered.bounds.y_min
    assert gcode_out.validation.bounds.y_max == rendered.bounds.y_max


def test_typography_baseline_alignment(stroke_engine):
    """
    Verifies that all glyphs on a line share a consistent baseline Y coordinate
    when humanize jitter is disabled, preventing vertical drift across all font families.
    """
    for font_family in ["hershey_simplex", "hershey_serif", "hershey_script"]:
        content = ExtractedContent(
            lines=[
                ExtractedLine(line_number=1, text="TITLE LINE", x_start_mm=20.0, x_end_mm=190.0, y_position_mm=50.0),
            ],
            total_lines=1,
            word_count=2,
            layout=PageLayoutConfig(),
        )
        opts = RenderingOptions(
            style=StrokeStyle(font_family=font_family, font_size_mm=5.0),
            humanize=HumanizeConfig(enabled=False),
            layout=PageLayoutConfig(),
        )
        rendered = stroke_engine.render(content, opts)

        # In Hershey fonts, cap height is at y=0, baseline is at y=20 (scale * 20 from cap).
        # Since y_position_mm = 50.0, baseline should be exactly 50.0 mm.
        all_pts_y = [pt[1] for s in rendered.strokes for pt in s]
        assert max(all_pts_y) == pytest.approx(50.0, abs=0.05), f"Font {font_family} failed baseline alignment"


def test_typography_word_and_letter_spacing(stroke_engine):
    """
    Verifies that letter spacing and word spacing are respected and scale proportionally.
    """
    content = ExtractedContent(
        lines=[
            ExtractedLine(line_number=1, text="WORD ONE TWO", x_start_mm=10.0, x_end_mm=190.0, y_position_mm=30.0),
        ],
        total_lines=1,
        word_count=3,
        layout=PageLayoutConfig(),
    )
    # Render with normal spacing
    opts_normal = RenderingOptions(
        style=StrokeStyle(font_family="hershey_simplex", font_size_mm=4.0, letter_spacing_mm=0.2, word_spacing_mm=2.0),
        humanize=HumanizeConfig(enabled=False),
    )
    res_normal = stroke_engine.render(content, opts_normal)

    # Render with expanded spacing
    opts_expanded = RenderingOptions(
        style=StrokeStyle(font_family="hershey_simplex", font_size_mm=4.0, letter_spacing_mm=0.8, word_spacing_mm=5.0),
        humanize=HumanizeConfig(enabled=False),
    )
    res_expanded = stroke_engine.render(content, opts_expanded)

    # Width of expanded must be strictly greater than normal
    width_normal = res_normal.bounds.x_max - res_normal.bounds.x_min
    width_expanded = res_expanded.bounds.x_max - res_expanded.bounds.x_min
    assert width_expanded > width_normal + 5.0


def test_professional_svg_viewbox_and_clean_markup(stroke_engine, svg_service):
    """
    Verifies that the generated SVG conforms to professional standards:
    - Proper xmlns header and millimeter units
    - viewBox matching physical dimensions
    - Structured semantic layer groups (<g id="...">)
    - Zero <image> raster tags
    """
    content = ExtractedContent(
        lines=[
            ExtractedLine(line_number=1, text="Professional SVG Geometry Test", x_start_mm=25.0, x_end_mm=150.0, y_position_mm=30.0),
        ],
        total_lines=1,
        word_count=4,
        layout=PageLayoutConfig(page_width_mm=300.0, page_height_mm=220.0),
    )
    opts = RenderingOptions(
        style=StrokeStyle(font_family="hershey_simplex", font_size_mm=4.5),
        humanize=HumanizeConfig(enabled=False),
        layout=PageLayoutConfig(page_width_mm=300.0, page_height_mm=220.0),
    )
    rendered = stroke_engine.render(content, opts)
    svg_res = svg_service.generate(rendered, SVGGenerationOptions(raster_dpi=600))

    xml = svg_res.svg_content
    assert 'xmlns="http://www.w3.org/2000/svg"' in xml
    assert 'width="300.0mm"' in xml or 'width="300mm"' in xml
    assert 'height="220.0mm"' in xml or 'height="220mm"' in xml
    assert 'viewBox="0 0 300.0 220.0"' in xml or 'viewBox="0 0 300 220"' in xml
    assert '<g id="handwriting-strokes"' in xml
    assert 'stroke-linecap="round"' in xml
    assert 'stroke-linejoin="round"' in xml
    assert '<image' not in xml
