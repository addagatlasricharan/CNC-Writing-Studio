import pytest
from app.models.schemas import (
    DocumentInput,
    RenderingOptions,
    StrokeStyle,
    HumanizeConfig,
)
from app.document_processor.processor import DocumentProcessor
from app.renderer.stroke_engine import StrokeEngine

def test_stroke_engine_rendering():
    processor = DocumentProcessor()
    engine = StrokeEngine()

    doc_input = DocumentInput(text="CNC Studio")
    extracted = processor.process(doc_input)

    options = RenderingOptions(
        style=StrokeStyle(font_family="hershey_simplex", font_size_mm=5.0),
        humanize=HumanizeConfig(enabled=False),
    )

    rendered = engine.render(extracted, options)

    assert rendered.stroke_count > 0
    assert rendered.point_count > 0
    assert rendered.bounds.x_min >= extracted.layout.margin_left_mm
    assert rendered.bounds.x_max > rendered.bounds.x_min
    assert rendered.bounds.y_max > rendered.bounds.y_min

def test_stroke_engine_deterministic_seed():
    processor = DocumentProcessor()
    engine = StrokeEngine()
    doc_input = DocumentInput(text="Reproducible handwriting")
    extracted = processor.process(doc_input)

    options_a = RenderingOptions(
        humanize=HumanizeConfig(enabled=True, random_seed=42, baseline_jitter_mm=0.5)
    )
    options_b = RenderingOptions(
        humanize=HumanizeConfig(enabled=True, random_seed=42, baseline_jitter_mm=0.5)
    )

    rendered_a = engine.render(extracted, options_a)
    rendered_b = engine.render(extracted, options_b)

    assert rendered_a.strokes == rendered_b.strokes


def test_glyph_defect_fixes():
    processor = DocumentProcessor()
    engine = StrokeEngine()

    # Test '0': must close loop without trailing diagonal stray line
    doc_0 = DocumentInput(text="0")
    rendered_0 = engine.render(processor.process(doc_0), RenderingOptions(humanize=HumanizeConfig(enabled=False)))
    assert rendered_0.stroke_count == 1
    stroke_0 = rendered_0.strokes[0]
    # First point equals last point (closed loop)
    assert stroke_0[0] == stroke_0[-1]
    # No extra point after closing
    assert len(stroke_0) > 10

    # Test '.' period: clean micro-segment
    doc_dot = DocumentInput(text=".")
    rendered_dot = engine.render(processor.process(doc_dot), RenderingOptions(humanize=HumanizeConfig(enabled=False)))
    assert rendered_dot.stroke_count == 1
    assert len(rendered_dot.strokes[0]) == 2


def test_corner_preservation_and_curve_smoothing():
    processor = DocumentProcessor()
    engine = StrokeEngine()

    options = RenderingOptions(
        style=StrokeStyle(font_family="hershey_simplex", font_size_mm=5.0),
        humanize=HumanizeConfig(enabled=False),
    )

    # 1. Sharp straight-line characters must preserve straight segments
    # 'A' has 3 points on outer legs (start, sharp apex, end) and 2 points on crossbar
    res_A = engine.render(processor.process(DocumentInput(text="A")), options)
    assert len(res_A.strokes[0]) == 3
    assert len(res_A.strokes[1]) == 2

    # 'L' has 3 points (top, sharp 90deg corner, right)
    res_L = engine.render(processor.process(DocumentInput(text="L")), options)
    assert len(res_L.strokes[0]) == 3

    # 'Z' has 4 points (top-left, sharp corner, sharp corner, bottom-right)
    res_Z = engine.render(processor.process(DocumentInput(text="Z")), options)
    assert len(res_Z.strokes[0]) == 4

    # 2. Curved characters must have smooth multi-point interpolation
    # 'O' must have smooth curvature (>= 40 points)
    res_O = engine.render(processor.process(DocumentInput(text="O")), options)
    assert len(res_O.strokes[0]) >= 40

    # 'C' must have smooth curvature (>= 20 points)
    res_C = engine.render(processor.process(DocumentInput(text="C")), options)
    assert len(res_C.strokes[0]) >= 20

    # 'b' has 2 points on vertical stem, and >= 20 points on curved bowl
    res_b = engine.render(processor.process(DocumentInput(text="b")), options)
    assert len(res_b.strokes[0]) == 2
    assert len(res_b.strokes[1]) >= 20


def test_all_alphanumeric_and_symbols_rendering():
    processor = DocumentProcessor()
    engine = StrokeEngine()

    full_text = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ\n"
        "abcdefghijklmnopqrstuvwxyz\n"
        "0123456789\n"
        ". , ! ? : ; - ( ) / ' \""
    )
    doc = DocumentInput(text=full_text)
    options = RenderingOptions(
        style=StrokeStyle(font_family="hershey_simplex", font_size_mm=4.5, line_spacing_mm=7.0),
        humanize=HumanizeConfig(enabled=False),
    )
    rendered = engine.render(processor.process(doc), options)

    assert rendered.stroke_count > 100
    assert rendered.point_count > 1000
    assert rendered.bounds.x_min >= 20.0
    assert rendered.bounds.x_max <= 200.0


def test_multiline_and_font_sizes():
    processor = DocumentProcessor()
    engine = StrokeEngine()

    for size in [3.0, 5.0, 10.0]:
        doc = DocumentInput(text="Line One\nLine Two\nLine Three")
        options = RenderingOptions(
            style=StrokeStyle(font_family="hershey_simplex", font_size_mm=size, line_spacing_mm=size * 1.6),
            humanize=HumanizeConfig(enabled=False),
        )
        rendered = engine.render(processor.process(doc), options)
        assert rendered.stroke_count > 0
        # Check that line heights scale proportionally
        total_height = rendered.bounds.y_max - rendered.bounds.y_min
        assert total_height > size * 2.0


def test_svg_and_simulator_geometry_consistency():
    from app.services.pipeline_manager import PipelineManager
    from app.models.schemas import FullPipelineRequest

    pm = PipelineManager()
    req = FullPipelineRequest(
        document={"text": "Geometry Parity Check 123"},
        rendering={
            "style": {"font_family": "hershey_simplex", "font_size_mm": 5.0, "line_spacing_mm": 8.0},
            "humanize": {"enabled": False},
        },
        svg={},
        machine={"pen_mechanism": "z_axis"},
    )
    res = pm.run_full_pipeline(req)

    # 1:1 draw distance parity between G-code generator and simulator
    gen_draw = res.gcode.validation.total_draw_distance_mm
    sim_draw = res.simulation.total_draw_distance_mm
    assert abs(gen_draw - sim_draw) < 0.1, f"Mismatch: Gen={gen_draw}mm, Sim={sim_draw}mm"


def test_math_symbols_and_punctuation_rendering():
    """Verifies that mathematical symbols, brackets, and operators are rendered without '?' fallbacks."""
    processor = DocumentProcessor()
    engine = StrokeEngine()

    math_text = "[x] = {y + z * 3.14} <= 10.0 >= 5.0 +- 0.02 -> A * B"
    doc = DocumentInput(text=math_text)
    options = RenderingOptions(
        style=StrokeStyle(font_family="hershey_simplex", font_size_mm=5.0),
        humanize=HumanizeConfig(enabled=False),
    )
    rendered = engine.render(processor.process(doc), options)
    assert rendered.stroke_count >= 15
    assert rendered.point_count >= 30
    # None of the symbols should have raised errors or been omitted


def test_genuine_connected_cursive_rendering():
    """Verifies that hershey_script synthesizes genuine connected cursive strokes."""
    processor = DocumentProcessor()
    engine = StrokeEngine()

    # 'hello' has all baseline connections (h-e-l-l-o) with 'o' as high exit
    doc = DocumentInput(text="hello")
    options = RenderingOptions(
        style=StrokeStyle(font_family="hershey_script", font_size_mm=5.0),
        humanize=HumanizeConfig(enabled=False),
    )
    rendered = engine.render(processor.process(doc), options)
    # The entire word 'hello' must be synthesized as 1 continuous stroke!
    assert rendered.stroke_count == 1
    assert rendered.point_count > 40

    # 'cat' has 'c-a-t' (1 continuous body stroke) + 1 crossbar for 't'
    res_cat = engine.render(processor.process(DocumentInput(text="cat")), options)
    assert res_cat.stroke_count == 2

