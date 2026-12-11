import math
import random
import pytest
from typing import List, Tuple
from app.models.schemas import (
    RenderedStrokes,
    MachineSettings,
    BoundingBox,
    PageLayoutConfig,
)
from app.gcode_generator.gcode_service import GCodeService
from app.simulator.toolpath_simulator import ToolpathSimulator


@pytest.fixture
def gcode_service():
    return GCodeService()


@pytest.fixture
def simulator():
    return ToolpathSimulator()


def test_2opt_tsp_travel_optimization_reduction(gcode_service):
    """
    MANDATORY REQUIREMENT (Phase 4):
    2-Opt reversible TSP stroke sorting must achieve >= 30% reduction in G0 transit distance
    compared with unordered / fragmented document strokes.
    """
    random.seed(42)
    strokes: List[List[Tuple[float, float]]] = []

    # Generate 10 lines of 8 words (80 strokes)
    for line_idx in range(10):
        y = 30.0 + line_idx * 15.0
        for word_idx in range(8):
            x = 25.0 + word_idx * 18.0
            stroke = [(x, y), (x + 3.0, y - 6.0), (x + 6.0, y)]
            strokes.append(stroke)

    # Scramble stroke order to simulate fragmented input
    shuffled_strokes = list(strokes)
    random.shuffle(shuffled_strokes)

    park = (0.0, 0.0)
    # Compute unoptimized rapid transit distance
    unopt_rapid = gcode_service._distance(park, shuffled_strokes[0][0])
    for s1, s2 in zip(shuffled_strokes[:-1], shuffled_strokes[1:]):
        unopt_rapid += gcode_service._distance(s1[-1], s2[0])
    unopt_rapid += gcode_service._distance(shuffled_strokes[-1][-1], park)

    # Apply 2-Opt TSP optimization
    opt_strokes = gcode_service.optimize_stroke_order(shuffled_strokes, start_pos=park)

    opt_rapid = gcode_service._distance(park, opt_strokes[0][0])
    for s1, s2 in zip(opt_strokes[:-1], opt_strokes[1:]):
        opt_rapid += gcode_service._distance(s1[-1], s2[0])
    opt_rapid += gcode_service._distance(opt_strokes[-1][-1], park)

    reduction_pct = ((unopt_rapid - opt_rapid) / unopt_rapid) * 100.0

    assert reduction_pct >= 30.0, f"Expected >= 30% reduction, achieved {reduction_pct:.2f}%"
    assert len(opt_strokes) == len(shuffled_strokes)


def test_circular_arc_g2_g3_biarc_conversion(gcode_service, simulator):
    """
    MANDATORY REQUIREMENT (Phase 4):
    Circular segments must convert to G2/G3 with strict endpoint radius tolerance <= 0.002 mm
    to prevent FluidNC Error 33, and simulator must accurately track arc travel.
    """
    # Sample a clean circular arc: 90 degrees CCW (G3) with radius 15.0 mm centered at (50, 50)
    angles = [i * (math.pi / 16) for i in range(9)]  # 0 to pi/2
    arc_pts = [(round(50.0 + 15.0 * math.cos(a), 4), round(50.0 + 15.0 * math.sin(a), 4)) for a in angles]

    rendered = RenderedStrokes(
        strokes=[arc_pts],
        stroke_count=1,
        point_count=len(arc_pts),
        bounds=BoundingBox(x_min=50.0, y_min=50.0, x_max=65.0, y_max=65.0),
        total_length_mm=15.0 * (math.pi / 2.0),
        layout=PageLayoutConfig(),
    )

    machine = MachineSettings(
        work_area_x_max=300.0,
        work_area_y_max=220.0,
        enable_arcs=True,
        arc_tolerance_mm=0.002,
        origin_corner="top_left",
    )

    gcode_res = gcode_service.validate_and_generate(rendered, machine)
    assert gcode_res.validation.is_valid is True

    # Check G2 or G3 emission
    gcode = gcode_res.gcode
    assert ("G2 " in gcode or "G3 " in gcode), "Expected G2 or G3 command in G-code output"

    # Simulate and verify kinematics
    sim = simulator.simulate(gcode)
    assert sim.is_valid is True
    # Arc distance must approximate quarter circumference: 15 * pi / 2 = 23.56 mm
    expected_dist = 15.0 * (math.pi / 2.0)
    assert sim.total_draw_distance_mm == pytest.approx(expected_dist, rel=0.05)


def test_automatic_g1_fallback_on_noisy_or_collinear_strokes(gcode_service):
    """
    MANDATORY REQUIREMENT (Phase 4):
    When curvature exceeds tolerance (|R1 - R2| > 0.002 mm) or segments are linear,
    the pipeline MUST automatically fall back to G1 linear moves.
    """
    # 1. Straight line
    straight = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0), (40.0, 40.0)]
    # 2. Noisy polyline with non-circular jitter
    noisy = [(50.0, 50.0), (55.0, 58.0), (62.0, 52.0), (70.0, 56.0)]

    rendered = RenderedStrokes(
        strokes=[straight, noisy],
        stroke_count=2,
        point_count=8,
        bounds=BoundingBox(x_min=10.0, y_min=10.0, x_max=70.0, y_max=58.0),
        total_length_mm=80.0,
        layout=PageLayoutConfig(),
    )

    machine = MachineSettings(
        enable_arcs=True,
        arc_tolerance_mm=0.002,
    )

    gcode_res = gcode_service.validate_and_generate(rendered, machine)
    assert gcode_res.validation.is_valid is True

    lines = [l for l in gcode_res.gcode.splitlines() if l.startswith("G1 ") and "Z" not in l]
    # Fallback to G1 must generate linear moves for straight and noisy strokes
    assert len(lines) >= 4


def test_bed_limit_clamping_and_validation(gcode_service):
    """
    MANDATORY REQUIREMENT (Phase 4):
    Points exceeding bed limits are safely clamped when auto_clamp_bed=True,
    preventing spurious aborts from minor floating point overshoots.
    """
    overshoot_stroke = [(-0.02, 10.0), (150.0, 100.0), (300.05, 220.03)]

    rendered = RenderedStrokes(
        strokes=[overshoot_stroke],
        stroke_count=1,
        point_count=3,
        bounds=BoundingBox(x_min=-0.02, y_min=10.0, x_max=300.05, y_max=220.03),
        total_length_mm=300.0,
        layout=PageLayoutConfig(),
    )

    # Without auto-clamp -> validation error
    machine_strict = MachineSettings(work_area_x_max=300.0, work_area_y_max=220.0, auto_clamp_bed=False)
    strict_res = gcode_service.validate_and_generate(rendered, machine_strict)
    assert strict_res.validation.is_valid is False

    # With auto-clamp -> clamped to [0, 300] and [0, 220], validation succeeds
    machine_clamp = MachineSettings(work_area_x_max=300.0, work_area_y_max=220.0, auto_clamp_bed=True)
    clamp_res = gcode_service.validate_and_generate(rendered, machine_clamp)
    assert clamp_res.validation.is_valid is True
    assert clamp_res.validation.bounds.x_min >= 0.0
    assert clamp_res.validation.bounds.x_max <= 300.0
    assert clamp_res.validation.bounds.y_min >= 0.0
    assert clamp_res.validation.bounds.y_max <= 220.0
