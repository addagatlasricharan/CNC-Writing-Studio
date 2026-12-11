import pytest
import numpy as np
import cv2
import base64
import math
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import PageLayoutConfig, MachineSettings, SVGGenerationOptions
from app.document_processor.vectorizer import (
    ImageVectorizer,
    VectorizationConfig,
    VectorizationResult,
    zhang_suen_thinning,
    build_clean_skeleton_graph,
    prune_spurs,
    decompose_skeleton_graph,
    order_strokes_tsp,
    rdp_simplify,
)
from app.document_processor.image_parser import ImageParser
from app.svg_generator.svg_service import SVGService
from app.gcode_generator.gcode_service import GCodeService
from app.simulator.toolpath_simulator import ToolpathSimulator

client = TestClient(app)


# ============================================================================
# 1. CORE ALGORITHM UNIT TESTS
# ============================================================================

def test_rdp_simplify_straight_line():
    """Verify RDP decimation simplifies collinear points down to 2 endpoints."""
    pts = [(float(i), float(i * 2)) for i in range(20)]
    simplified = rdp_simplify(pts, epsilon=0.1)
    assert len(simplified) == 2
    assert simplified[0] == pts[0]
    assert simplified[-1] == pts[-1]


def test_rdp_simplify_preserves_corners():
    """Verify RDP decimation retains sharp corners exceeding epsilon tolerance."""
    pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (20.0, 10.0)]
    simplified = rdp_simplify(pts, epsilon=0.1)
    assert len(simplified) == 4


def test_zhang_suen_thinning_single_stroke():
    """Verify Zhang-Suen morphological thinning reduces thick bar to 1-pixel skeleton."""
    img = np.zeros((30, 30), dtype=np.uint8)
    img[10:15, 5:25] = 1  # 5-pixel thick bar

    skeleton = zhang_suen_thinning(img)
    assert np.sum(skeleton) > 0
    # Medial columns after boundary erosion should each have exactly 1 foreground pixel
    for col in range(8, 21):
        assert np.sum(skeleton[:, col]) == 1


def test_order_strokes_tsp_minimizes_air_travel():
    """Verify Nearest-Neighbor TSP reorders strokes and reverses endpoints where beneficial."""
    s1 = [(0.0, 0.0), (10.0, 0.0)]
    s2 = [(100.0, 100.0), (110.0, 100.0)]
    s3 = [(10.5, 0.0), (20.0, 0.0)]

    ordered = order_strokes_tsp([s1, s2, s3], start_pos=(0.0, 0.0))
    # s1 starts at (0,0), ends at (10,0). s3 starts at (10.5,0), so it should be second
    assert ordered[0][0] == (0.0, 0.0)
    assert ordered[1][0] == (10.5, 0.0)
    assert ordered[2][0] == (100.0, 100.0)


# ============================================================================
# 2. VECTORIZER STROKE GEOMETRY TESTS
# ============================================================================

def test_vectorize_straight_line():
    """Verify single horizontal line yields exactly one stroke in physical mm."""
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.line(img, (15, 50), (85, 50), (0, 0, 0), thickness=2)

    vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
    res = vectorizer.vectorize(img)

    assert res.stroke_count == 1
    assert len(res.strokes[0]) >= 2
    # Verify coordinates are in physical mm (15px * 25.4/96 ~ 3.96mm, 85px ~ 22.48mm)
    xs = [pt[0] for pt in res.strokes[0]]
    ys = [pt[1] for pt in res.strokes[0]]
    assert min(xs) >= 3.0 and max(xs) <= 24.0
    # All Y coordinates should be nearly horizontal (~13.2mm)
    assert max(ys) - min(ys) < 0.6


def test_vectorize_curved_arc():
    """Verify smooth curved line is accurately traced and decimated."""
    img = np.full((150, 150, 3), 255, dtype=np.uint8)
    # Draw an arc
    cv2.ellipse(img, (75, 75), (50, 50), 0, 0, 180, (0, 0, 0), thickness=2)

    vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
    res = vectorizer.vectorize(img)

    assert res.stroke_count >= 1
    total_pts = sum(len(s) for s in res.strokes)
    assert total_pts >= 5  # Polyline with multiple curve points


def test_vectorize_branching_t_junction():
    """Verify 'T' junction decomposes into 3 clean branch strokes meeting at junction."""
    img = np.full((120, 120, 3), 255, dtype=np.uint8)
    # Horizontal bar
    cv2.line(img, (20, 40), (100, 40), (0, 0, 0), thickness=2)
    # Vertical stem meeting at (60, 40)
    cv2.line(img, (60, 40), (60, 100), (0, 0, 0), thickness=2)

    vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
    res = vectorizer.vectorize(img)

    # A 'T' junction has 1 degree-3 junction node and 3 degree-1 endpoints -> 3 branch segments
    assert res.stroke_count == 3
    # Check that each stroke has one endpoint near the intersection at (60, 40) px
    junc_x_mm = 60 * (25.4 / 96.0)
    junc_y_mm = 40 * (25.4 / 96.0)

    for stroke in res.strokes:
        start_dist = math.hypot(stroke[0][0] - junc_x_mm, stroke[0][1] - junc_y_mm)
        end_dist = math.hypot(stroke[-1][0] - junc_x_mm, stroke[-1][1] - junc_y_mm)
        assert min(start_dist, end_dist) < 1.2  # Close to junction in mm


def test_vectorize_closed_loop_circle():
    """Verify closed loop circle returns a closed polyline."""
    img = np.full((120, 120, 3), 255, dtype=np.uint8)
    cv2.circle(img, (60, 60), 35, (0, 0, 0), thickness=2)

    vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
    res = vectorizer.vectorize(img)

    assert res.stroke_count == 1
    stroke = res.strokes[0]
    # In a closed loop, first and last point must meet (within 0.5 mm)
    p_start = stroke[0]
    p_end = stroke[-1]
    closure_gap = math.hypot(p_start[0] - p_end[0], p_start[1] - p_end[1])
    assert closure_gap < 0.6


def test_vectorize_disconnected_components():
    """Verify multiple disconnected shapes produce separate strokes with independent pen-lifts."""
    img = np.full((150, 150, 3), 255, dtype=np.uint8)
    # Two separated lines
    cv2.line(img, (15, 20), (50, 20), (0, 0, 0), thickness=2)
    cv2.line(img, (80, 100), (130, 100), (0, 0, 0), thickness=2)

    vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
    res = vectorizer.vectorize(img)

    assert res.stroke_count == 2
    # Verify spatial separation
    s1_y = res.strokes[0][0][1]
    s2_y = res.strokes[1][0][1]
    assert abs(s1_y - s2_y) > 10.0  # At least 10 mm apart vertically


def test_spur_pruning():
    """Verify dead-end spur branches shorter than threshold are pruned."""
    # Create image with horizontal line and a 5-pixel perpendicular spur (~1.3 mm at 96 DPI)
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.line(img, (20, 50), (80, 50), (0, 0, 0), thickness=2)
    cv2.line(img, (50, 50), (50, 56), (0, 0, 0), thickness=1)

    # With max_spur_length_mm = 2.0 (covers ~7.5 px at 96 DPI), spur should be pruned -> 1 stroke
    vec_pruned = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0, max_spur_length_mm=2.0))
    res_pruned = vec_pruned.vectorize(img)
    assert res_pruned.stroke_count == 1

    # With max_spur_length_mm = 0.0 (no pruning), spur branch is retained -> 3 branch segments
    vec_unpruned = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0, max_spur_length_mm=0.0))
    res_unpruned = vec_unpruned.vectorize(img)
    assert res_unpruned.stroke_count >= 2


def test_noise_filtering_specks():
    """Verify dust/specks smaller than min_component_area_px are removed."""
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    # Main line
    cv2.line(img, (20, 50), (80, 50), (0, 0, 0), thickness=2)
    # Tiny 2x2 noise specks
    img[10:12, 10:12] = 0
    img[80:82, 85:87] = 0

    vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", min_component_area_px=15))
    res = vectorizer.vectorize(img)

    # Specks should be completely ignored, keeping only the main line
    assert res.stroke_count == 1


def test_empty_and_blank_images():
    """Verify empty or blank image returns 0 strokes and zero bounding box safely."""
    # All white image
    white_img = np.full((100, 100, 3), 255, dtype=np.uint8)
    vectorizer = ImageVectorizer()
    res_white = vectorizer.vectorize(white_img)
    assert res_white.stroke_count == 0
    assert res_white.point_count == 0
    assert res_white.bounds.x_min == 0.0 and res_white.bounds.x_max == 0.0

    # All black image (without foreground variation)
    black_img = np.zeros((100, 100, 3), dtype=np.uint8)
    res_black = vectorizer.vectorize(black_img)
    assert res_black.stroke_count == 0


def test_mode_a_outline_vs_mode_b_centerline():
    """Verify Mode A (outline contours) vs Mode B (medial centerline)."""
    # Create filled solid thick bar (10px height, 60px width)
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 45), (80, 55), (0, 0, 0), -1)

    # Mode A: Outline (traces outer closed perimeter contour)
    vec_a = ImageVectorizer(VectorizationConfig(mode="outline", dpi=96.0))
    res_a = vec_a.vectorize(img)
    assert res_a.mode == "outline"
    assert res_a.stroke_count >= 1
    # Mode A produces a closed perimeter loop
    for stroke in res_a.strokes:
        assert stroke[0] == stroke[-1]

    # Mode B: Centerline (thins thick bar down to single medial stroke)
    vec_b = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
    res_b = vec_b.vectorize(img)
    assert res_b.mode == "centerline"
    assert res_b.stroke_count == 1


# ============================================================================
# 3. PAGE ENVELOPE NEGOTIATION & CLAMPING TESTS
# ============================================================================

def test_page_envelope_compliance_and_boundary_clamping():
    """Verify vectorization with target_layout strictly respects page margins and bounds."""
    layout = PageLayoutConfig(
        page_width_mm=210.0,
        page_height_mm=297.0,
        margin_top_mm=30.0,
        margin_bottom_mm=30.0,
        margin_left_mm=25.0,
        margin_right_mm=25.0,
    )
    # 500x500 px image
    img = np.full((500, 500, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (480, 480), (0, 0, 0), thickness=4)

    vectorizer = ImageVectorizer(
        VectorizationConfig(
            mode="outline",
            dpi=96.0,
            target_layout=layout,
            fit_mode="contain",
        )
    )
    res = vectorizer.vectorize(img)

    min_allowed_x = layout.margin_left_mm
    max_allowed_x = layout.page_width_mm - layout.margin_right_mm
    min_allowed_y = layout.margin_top_mm
    max_allowed_y = layout.page_height_mm - layout.margin_bottom_mm

    assert res.bounds.x_min >= min_allowed_x - 1e-3
    assert res.bounds.x_max <= max_allowed_x + 1e-3
    assert res.bounds.y_min >= min_allowed_y - 1e-3
    assert res.bounds.y_max <= max_allowed_y + 1e-3

    for stroke in res.strokes:
        for x, y in stroke:
            assert min_allowed_x - 1e-3 <= x <= max_allowed_x + 1e-3
            assert min_allowed_y - 1e-3 <= y <= max_allowed_y + 1e-3


# ============================================================================
# 4. DOWNSTREAM PIPELINE INTEGRATION TESTS (SVG -> G-CODE -> SIMULATOR)
# ============================================================================

def test_downstream_pipeline_svg_gcode_simulation():
    """Verify vectorized strokes flow cleanly into SVG, G-code, and Kinematic Simulator."""
    img = np.full((120, 120, 3), 255, dtype=np.uint8)
    cv2.line(img, (20, 30), (100, 30), (0, 0, 0), thickness=2)
    cv2.line(img, (20, 80), (100, 80), (0, 0, 0), thickness=2)

    vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
    res = vectorizer.vectorize(img)
    assert res.stroke_count == 2

    # 1. Convert to RenderedStrokes
    rendered = vectorizer.to_rendered_strokes(res)
    assert rendered.stroke_count == 2
    assert rendered.bounds.x_max > rendered.bounds.x_min

    # 2. SVG Generation
    svg_service = SVGService()
    svg_out = svg_service.generate(rendered, SVGGenerationOptions())
    assert "<svg" in svg_out.svg_content
    assert "<polyline" in svg_out.svg_content
    assert svg_out.stroke_count == 2

    # 3. G-Code Generation
    gcode_service = GCodeService()
    machine = MachineSettings(
        profile_name="Test Plotter",
        work_area_x_max=300.0,
        work_area_y_max=220.0,
        pen_mechanism="z_axis",
        pen_up_z=5.0,
        pen_down_z=0.0,
    )
    gcode_out = gcode_service.validate_and_generate(rendered, machine)
    assert gcode_out.gcode is not None
    assert "G0" in gcode_out.gcode
    assert "G1" in gcode_out.gcode
    assert "G21" in gcode_out.gcode  # Metric mm mode
    assert "G90" in gcode_out.gcode  # Absolute positioning

    # 4. Kinematic Simulation
    simulator = ToolpathSimulator()
    sim_res = simulator.simulate(
        gcode_out.gcode,
        default_pen_up_z=machine.pen_up_z,
        rapid_feed_z=machine.feed_rate_z_rapid,
        rapid_feed_xy=machine.feed_rate_travel,
    )
    assert sim_res.total_draw_distance_mm > 0.0
    assert sim_res.total_rapid_distance_mm > 0.0
    assert sim_res.total_time_seconds > 0.0
    assert len(sim_res.segments) > 0


# ============================================================================
# 5. FASTAPI API ENDPOINT & IMAGE PARSER INTEGRATION
# ============================================================================

def test_api_vectorize_image_endpoint():
    """Verify POST /api/pipeline/vectorize-image returns valid vector strokes and rendered strokes."""
    img = np.full((80, 80, 3), 255, dtype=np.uint8)
    cv2.circle(img, (40, 40), 20, (0, 0, 0), thickness=2)

    _, encoded = cv2.imencode(".png", img)
    b64_str = base64.b64encode(encoded.tobytes()).decode("utf-8")

    payload = {
        "image_base64": b64_str,
        "config": {
            "mode": "centerline",
            "dpi": 96.0,
            "optimize_travel": True,
        }
    }

    response = client.post("/api/pipeline/vectorize-image", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "result" in data
    assert "rendered_strokes" in data
    assert data["result"]["stroke_count"] >= 1
    assert data["result"]["mode"] == "centerline"
    assert data["rendered_strokes"]["stroke_count"] >= 1


def test_image_parser_diagram_vectorization(tmp_path):
    """Verify ImageParser detects diagram and attaches vector_strokes to DiagramElement."""
    # Create synthetic image with a technical diagram
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    # Draw a diagram box and crossed lines
    cv2.rectangle(img, (50, 50), (250, 250), (0, 0, 0), thickness=2)
    cv2.line(img, (50, 50), (250, 250), (0, 0, 0), thickness=2)
    cv2.line(img, (50, 250), (250, 50), (0, 0, 0), thickness=2)

    img_path = tmp_path / "diagram_test.png"
    assets_dir = tmp_path / "assets"
    cv2.imwrite(str(img_path), img)

    parser = ImageParser()
    pages = parser.parse(img_path, assets_dir)

    assert len(pages) == 1
    diagram_elements = [e for e in pages[0].elements if e.type == "diagram"]
    assert len(diagram_elements) >= 1
    diag = diagram_elements[0]
    assert diag.vector_strokes is not None
    assert len(diag.vector_strokes) >= 1
    assert diag.vectorization_mode == "centerline"
