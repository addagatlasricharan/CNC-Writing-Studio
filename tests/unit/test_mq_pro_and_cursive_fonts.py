"""
Unit and end-to-end verification tests for:
1. Refined calligraphic Hershey Script cursive glyphs & bridges.
2. EasyDraw MQ_PRO handwriting catalogue fonts (15, 18, 19, 20_ultra, 30_ultra, 38, 40, 41).
3. Plotter Studio text alignment (left, center, right) & effective cursive spacing.
"""

from pathlib import Path
import pytest

from app.document_processor.processor import DocumentProcessor
from app.models.schemas import (
    DocumentInput,
    FullPipelineRequest,
    HumanizeConfig,
    MachineSettings,
    PageLayoutConfig,
    RenderingOptions,
    StrokeStyle,
    SVGGenerationOptions,
)
from app.renderer.cursive_data import (
    CURSIVE_DIGITS_AND_PUNCT,
    CURSIVE_LOWERCASE_GLYPHS,
    CURSIVE_UPPERCASE_GLYPHS,
)
from app.renderer.hershey_data import FONTS, MQ_PRO_CURSIVE_FONTS, effective_letter_spacing
from app.renderer.stroke_engine import StrokeEngine
from app.services.pipeline_manager import PipelineManager


MQ_PRO_NAMES = [
    "mq_pro_15",
    "mq_pro_18",
    "mq_pro_19",
    "mq_pro_20_ultra",
    "mq_pro_30_ultra",
    "mq_pro_38",
    "mq_pro_40",
    "mq_pro_41",
]


def test_cursive_glyph_tables_complete_and_bounded():
    """Verify full calligraphic cursive A-Z, a-z, digits 0-9 and punctuation tables."""
    for ch in "abcdefghijklmnopqrstuvwxyz":
        assert ch in CURSIVE_LOWERCASE_GLYPHS
        assert CURSIVE_LOWERCASE_GLYPHS[ch]["strokes"]

    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        assert ch in CURSIVE_UPPERCASE_GLYPHS
        strokes = CURSIVE_UPPERCASE_GLYPHS[ch]["strokes"]
        assert strokes
        max_y = max(pt[1] for st in strokes for pt in st)
        assert max_y <= 20.0 + 1e-6, f"Cursive capital '{ch}' dipped below baseline y=20.0 (max_y={max_y})"

    for ch in "0123456789.,!?-:'\"()/":
        assert ch in CURSIVE_DIGITS_AND_PUNCT
        assert CURSIVE_DIGITS_AND_PUNCT[ch]["strokes"]


def test_hershey_script_high_waistline_bridges_and_ligatures():
    """Verify continuous cursive words and high-waistline bridges after b/o/v/w."""
    processor = DocumentProcessor(font_family="hershey_script")
    engine = StrokeEngine()
    opts = RenderingOptions(
        style=StrokeStyle(font_family="hershey_script", font_size_mm=6.0),
        humanize=HumanizeConfig(enabled=False),
    )

    # Single-stroke lowercase words
    res_hello = engine.render(processor.process(DocumentInput(text="hello"), font_family="hershey_script"), opts)
    assert res_hello.stroke_count == 1

    # High-waistline bridges should remain smoothly elevated instead of dropping to baseline
    res_over = engine.render(processor.process(DocumentInput(text="over"), font_family="hershey_script"), opts)
    assert res_over.stroke_count == 1
    assert res_over.point_count > 45

    # Mixed uppercase + lowercase + digits + punctuation renders cleanly
    res_mix = engine.render(
        processor.process(DocumentInput(text="Dear Sarah, 12 June 2026!"), font_family="hershey_script"),
        opts,
    )
    assert res_mix.stroke_count >= 6
    assert res_mix.bounds.x_max > res_mix.bounds.x_min


@pytest.mark.parametrize("font_name", MQ_PRO_NAMES)
def test_mq_pro_fonts_registered_and_valid_pipeline(font_name: str):
    """Every extracted MQ_PRO font renders valid SVG + G-code end-to-end across mixed text."""
    assert font_name in FONTS
    glyph_table = FONTS[font_name]
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?":
        assert ch in glyph_table, f"Missing '{ch}' in {font_name}"
        assert glyph_table[ch]["strokes"], f"Empty stroke list for '{ch}' in {font_name}"

    pm = PipelineManager()
    layout = PageLayoutConfig(
        page_width_mm=210.0,
        page_height_mm=297.0,
        margin_left_mm=15.0,
        margin_right_mm=15.0,
        margin_top_mm=15.0,
        margin_bottom_mm=15.0,
    )
    req = FullPipelineRequest(
        document=DocumentInput(
            text="Dear Sarah, thank you so much! 12 June 2026\nThe quick brown fox jumps over the lazy dog",
            format="raw",
            layout=layout,
        ),
        rendering=RenderingOptions(
            layout=layout,
            style=StrokeStyle(font_family=font_name, font_size_mm=5.0, line_spacing_mm=9.0),
            humanize=HumanizeConfig(enabled=True, random_seed=42),
        ),
        svg=SVGGenerationOptions(),
        machine=MachineSettings(),
    )
    res = pm.run_full_pipeline(req)
    assert res.rendered.stroke_count >= 50
    assert res.rendered.point_count >= 400
    assert "<polyline" in res.svg.svg_content or "<path" in res.svg.svg_content
    assert res.gcode.validation.is_valid is True


def test_effective_letter_spacing_and_text_alignment():
    """Verify cursive spacing scaling and left/center/right alignment through full pipeline."""
    assert effective_letter_spacing("hershey_script", 1.0) == pytest.approx(0.20)
    for fn in MQ_PRO_CURSIVE_FONTS:
        assert effective_letter_spacing(fn, 1.0) == pytest.approx(0.25)
    assert effective_letter_spacing("mq_pro_20_ultra", 1.0) == pytest.approx(0.55)
    assert effective_letter_spacing("hershey_simplex", 1.0) == pytest.approx(1.0)

    pm = PipelineManager()
    layout = PageLayoutConfig(
        page_width_mm=210.0,
        page_height_mm=297.0,
        margin_left_mm=20.0,
        margin_right_mm=20.0,
        margin_top_mm=20.0,
        margin_bottom_mm=20.0,
    )
    x_mins = {}
    for align in ("left", "center", "right"):
        res = pm.run_full_pipeline(
            FullPipelineRequest(
                document=DocumentInput(text="Hello World", layout=layout),
                rendering=RenderingOptions(
                    layout=layout,
                    style=StrokeStyle(font_family="mq_pro_19", font_size_mm=5.0, text_align=align),
                    humanize=HumanizeConfig(enabled=False),
                ),
                svg=SVGGenerationOptions(),
                machine=MachineSettings(),
            )
        )
        assert res.gcode.validation.is_valid is True
        x_mins[align] = res.rendered.bounds.x_min

    assert x_mins["left"] < x_mins["center"] < x_mins["right"]
    assert x_mins["left"] == pytest.approx(20.0, abs=2.0)


def test_frontend_exposes_all_mq_pro_fonts_and_text_align():
    """Confirm Plotter Studio & Document Engine dropdowns expose all MQ_PRO fonts cleanly."""
    root = Path(__file__).resolve().parents[2]
    html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (root / "frontend" / "app" / "studio.js").read_text(encoding="utf-8")

    for font_name in MQ_PRO_NAMES:
        assert html.count(f'value="{font_name}"') >= 2, f"{font_name} missing from HTML select controls"
    assert "text_align" in js
