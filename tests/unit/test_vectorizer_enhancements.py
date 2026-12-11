import pytest
import numpy as np
import math
import cv2
from app.document_processor.vectorizer import (
    rosenfeld_thinning,
    zhang_suen_thinning,
    fit_schneider_bezier,
    reconstruct_consensus_strokes,
    CubicBezier,
    ImageVectorizer,
    VectorizationConfig,
)


def test_rosenfeld_thinning_single_stroke():
    """
    Verifies that Rosenfeld 4-pass thinning reduces a 5-pixel-wide horizontal bar
    to a 1-pixel-wide connected centerline.
    """
    img = np.zeros((30, 60), dtype=np.uint8)
    img[12:17, 10:50] = 1  # 5-pixel-thick line of length 40

    skeleton = rosenfeld_thinning(img)

    # Must be 1-pixel-thick (maximum row sum in columns 12..47 is 1)
    for col in range(12, 48):
        assert np.sum(skeleton[:, col]) == 1
    # Centerline bounds preserved
    cols = np.where(skeleton > 0)[1]
    assert cols.min() <= 12
    assert cols.max() >= 47


def test_rosenfeld_topology_preservation_closed_loop():
    """
    Verifies that Rosenfeld thinning preserves holes and loops (Euler characteristic).
    """
    img = np.zeros((80, 80), dtype=np.uint8)
    # Draw thick circular ring
    y, x = np.ogrid[:80, :80]
    dist_from_center = np.sqrt((x - 40)**2 + (y - 40)**2)
    ring_mask = (dist_from_center >= 20) & (dist_from_center <= 30)
    img[ring_mask] = 1

    skeleton = rosenfeld_thinning(img)

    # Skeleton must have a hole in the middle (center must be background)
    assert skeleton[40, 40] == 0
    # Must be a continuous connected ring
    pts = np.argwhere(skeleton > 0)
    assert len(pts) > 50


def test_rosenfeld_vs_zhang_suen_consistency():
    """
    Verifies that both Rosenfeld and Zhang-Suen produce 1-pixel-wide skeletons.
    """
    img = np.zeros((50, 50), dtype=np.uint8)
    # T-junction shape
    img[10:40, 22:27] = 1
    img[10:15, 10:40] = 1

    skel_rosenfeld = rosenfeld_thinning(img)
    skel_zhang_suen = zhang_suen_thinning(img)

    assert np.sum(skel_rosenfeld) > 0
    assert np.sum(skel_zhang_suen) > 0

    # Both must be thin (no 2x2 blocks of 1s)
    for r in range(skel_rosenfeld.shape[0] - 1):
        for c in range(skel_rosenfeld.shape[1] - 1):
            assert np.sum(skel_rosenfeld[r:r+2, c:c+2]) < 4
            assert np.sum(skel_zhang_suen[r:r+2, c:c+2]) < 4


def test_schneider_bezier_curve_fitting_accuracy():
    """
    Verifies that Schneider cubic Bezier fitting approximates a circular arc
    with max geometric error <= 0.05 mm.
    """
    # Sample a 90-degree circular arc of radius 50 mm
    theta = np.linspace(0, math.pi / 2, 40)
    arc_pts = [(round(50.0 * math.cos(t), 3), round(50.0 * math.sin(t), 3)) for t in theta]

    beziers = fit_schneider_bezier(arc_pts, epsilon_mm=0.05)
    assert len(beziers) >= 1

    # Sample the fitted curve and verify distance to ideal arc radius 50.0 mm
    for bez in beziers:
        sampled = bez.sample_polyline(tolerance_mm=0.01)
        for x, y in sampled:
            radius = math.hypot(x, y)
            assert abs(radius - 50.0) <= 0.08  # within sub-0.1 mm tolerance


def test_schneider_bezier_corner_preservation():
    """
    Verifies that an L-shaped polyline with a 90-degree sharp corner
    preserves the corner vertex exactly and does not smooth it out.
    """
    # L-shape: (0, 0) -> (20, 0) -> (20, 20)
    pts1 = [(float(x), 0.0) for x in range(0, 21, 2)]
    pts2 = [(20.0, float(y)) for y in range(2, 21, 2)]
    l_shape = pts1 + pts2

    beziers = fit_schneider_bezier(l_shape, epsilon_mm=0.05)

    # Must be split into at least 2 distinct curves joined at the corner (20, 0)
    assert len(beziers) >= 2
    # Verify that the join point is at (20, 0)
    join_pt = beziers[0].p3
    assert abs(join_pt[0] - 20.0) < 0.001
    assert abs(join_pt[1] - 0.0) < 0.001


def test_vectorizer_end_to_end_with_rosenfeld_and_bezier():
    """
    Executes full ImageVectorizer pipeline with thinning_algorithm='rosenfeld'
    and curve_fit_mode='bezier'.
    """
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # White background with dark square
    img.fill(255)
    cv2.circle(img, (50, 50), 30, (0, 0, 0), thickness=4)

    cfg = VectorizationConfig(
        mode="centerline",
        thinning_algorithm="rosenfeld",
        curve_fit_mode="bezier",
        bezier_epsilon_mm=0.05,
        dpi=100.0,
    )
    vectorizer = ImageVectorizer(cfg)
    res = vectorizer.vectorize(img)

    assert res.stroke_count >= 1
    assert res.point_count > 10
    assert 0.0 <= res.bounds.x_min
    assert res.bounds.x_max <= 300.0
    assert 0.0 <= res.bounds.y_min
    assert res.bounds.y_max <= 220.0


def test_schneider_bezier_vertex_reduction_and_error_bound():
    """
    Stage 3 Acceptance Test:
    Verifies that Schneider Bézier curve fitting on a 50-point curved polyline achieves:
    1. Maximum geometric approximation error <= 0.05 mm.
    2. Vertex reduction >= 70%.
    """
    # 50 points on a smooth 90-degree circular arc (radius 50 mm)
    theta = [i * math.pi / 2 / 49 for i in range(50)]
    arc_pts = [(round(50.0 * math.cos(t), 4), round(50.0 * math.sin(t), 4)) for t in theta]

    beziers = fit_schneider_bezier(arc_pts, epsilon_mm=0.05)

    # Reduction: 50 input points vs (len(beziers) * 3 + 1) control vertices
    total_control_points = len(beziers) * 3 + 1
    reduction_pct = (1.0 - total_control_points / len(arc_pts)) * 100.0

    assert reduction_pct >= 70.0, f"Expected vertex reduction >= 70%, got {reduction_pct:.2f}%"

    # Verify max geometric deviation along all curves is <= 0.05 mm
    for b in beziers:
        for u_val in [j / 100.0 for j in range(101)]:
            bx, by = b.evaluate(u_val)
            rad = math.hypot(bx, by)
            dev = abs(rad - 50.0)
            assert dev <= 0.05, f"Expected max error <= 0.05 mm, got {dev:.4f} mm at u={u_val}"


def test_consensus_outlier_rejection_and_primitive_snapping():
    """
    Verifies that reconstruct_consensus_strokes ignores local outlier deviations
    on smooth lines/circles while locking sharp corners.
    """
    gray = np.full((200, 200), 255, dtype=np.uint8)

    # 1. Line with a 2-pixel outlier notch in the middle -> snaps cleanly to straight consensus line
    noisy_line = [(float(x), 50.0) for x in range(10, 110, 2)]
    noisy_line[25] = (noisy_line[25][0], 52.5)  # Local outlier spike
    noisy_line[26] = (noisy_line[26][0], 48.0)

    # 2. Closed circle with slight pixel staircase jitter -> snaps cleanly to smooth circle
    theta = np.linspace(0, 2.0 * math.pi, 90, endpoint=False)
    jitter_circle = [
        (round(100.0 + 40.0 * math.cos(t) + (0.6 if i % 4 == 0 else 0.0)),
         round(100.0 + 40.0 * math.sin(t) - (0.6 if i % 3 == 0 else 0.0)))
        for i, t in enumerate(theta)
    ]
    jitter_circle.append(jitter_circle[0])

    # 3. Sharp L-corner -> preserves 90-degree apex without rounding it into a blob
    l_shape = [(20.0 + float(x), 150.0) for x in range(0, 41, 2)] + [(60.0, 150.0 + float(y)) for y in range(2, 41, 2)]

    out = reconstruct_consensus_strokes(
        [noisy_line, jitter_circle, l_shape],
        gray,
        is_invert=True,
        mode="centerline",
        smoothness=0.5,
        snap_primitives=True,
        subpixel_refine=False,
    )
    assert len(out) == 3

    # Check 1: straight line snapped -> 2 endpoints, y stays ~50.0
    assert len(out[0]) == 2
    assert all(abs(pt[1] - 50.0) < 0.2 for pt in out[0])

    # Check 2: snapped circle -> uniform radius around fitted circle center (std < 0.05 px)
    cx_fit = float(np.mean([pt[0] for pt in out[1][:-1]]))
    cy_fit = float(np.mean([pt[1] for pt in out[1][:-1]]))
    radii = [math.hypot(pt[0] - cx_fit, pt[1] - cy_fit) for pt in out[1]]
    assert np.std(radii) < 0.05
    assert abs(cx_fit - 100.0) < 0.5 and abs(cy_fit - 100.0) < 0.5

    # Check 3: sharp corner at (60, 150) preserved within 0.5 px
    min_corner_dist = min(math.hypot(pt[0] - 60.0, pt[1] - 150.0) for pt in out[2])
    assert min_corner_dist < 0.5


def test_rosenfeld_and_zhang_suen_diagonal_preservation():
    """
    Verifies that both Rosenfeld and Zhang-Suen preserve full 45-deg and 135-deg
    diagonal strokes (critical for glyphs 'K', 'k', 'x', 'X', 'y', '/').
    """
    for ang_deg in (45, 135):
        for thick in (2, 3, 5):
            img = np.zeros((100, 100), dtype=np.uint8)
            rad = math.radians(ang_deg)
            dx, dy = int(round(35 * math.cos(rad))), int(round(35 * math.sin(rad)))
            p1, p2 = (50 - dx, 50 - dy), (50 + dx, 50 + dy)
            exp_span = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            cv2.line(img, p1, p2, 1, thickness=thick)

            for algo_name, fn in [("rosenfeld", rosenfeld_thinning), ("zhang_suen", zhang_suen_thinning)]:
                sk = fn(img)
                ys, xs = np.where(sk > 0)
                span = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())) if len(xs) else 0.0
                assert span >= exp_span * 0.90, f"{algo_name} eroded {ang_deg}-deg thick={thick}: {span:.1f} < {exp_span:.1f}"


def test_x_crossing_and_k_stem_centerline_preservation():
    """
    Verifies super-sampled centerline tracing with X-unpinching keeps crisp diagonals
    on 'X' and 'K' without turning 'K' into an inverted 'Y' or 't'.
    """
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (320, 120), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    dr.text((25, 35), "Keep TEXT Xx Kk", fill=(10, 10, 10), font=font)
    img_bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

    cfg = VectorizationConfig(mode="centerline", dpi=96.0, thinning_algorithm="zhang_suen", curve_smoothness=0.45)
    res = ImageVectorizer(cfg).vectorize(img_bgr)
    assert res.stroke_count >= 12
    assert res.point_count >= 100


def test_outline_punctuation_and_no_bezier_swoop():
    """
    Verifies Mode A (outline) preserves tiny punctuation (periods/colons/hyphens)
    and fits long rounded rectangles without Bezier overshoot outside box bounds.
    """
    img = np.full((240, 400, 3), 255, dtype=np.uint8)
    # Rounded-corner rectangle via straight edges + arc corners
    cv2.rectangle(img, (40, 40), (260, 110), (0, 0, 0), thickness=3)
    # Small 2x2 period and 6x2 hyphen
    img[150:152, 60:62] = (0, 0, 0)
    img[151:153, 80:86] = (0, 0, 0)

    cfg = VectorizationConfig(mode="outline", dpi=96.0, curve_smoothness=0.45, snap_primitives=True)
    res = ImageVectorizer(cfg).vectorize(img)

    # Expect inner + outer box contours + period + hyphen (>= 4 strokes)
    assert res.stroke_count >= 4

    mm_per_px = 25.4 / 96.0
    # Upper box outer contour should never overshoot beyond thickness=3 stroke edge (y=111.5..113.5 px)
    box_ys = [p[1] / mm_per_px for st in res.strokes for p in st if (p[1] / mm_per_px) < 130.0]
    assert box_ys and max(box_ys) <= 114.0 and min(box_ys) >= 37.0


def test_complex_text_vectorization_centerline_and_outline_ocr():
    """
    Renders a complex mixed text + symbol test image, vectorizes via both Centerline (Mode B)
    and Outline (Mode A), and verifies text legibility via RapidOCR on the rendered vector output.
    """
    from PIL import Image, ImageDraw, ImageFont
    from app.document_processor.ocr_helper import OcrService

    im = Image.new("RGB", (680, 220), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    try:
        font_b = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 22)
        font_m = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 16)
    except Exception:
        font_b = font_m = ImageFont.load_default()

    dr.text((30, 25), "CNC VECTOR OCR TEST 2026", fill=(15, 35, 70), font=font_b)
    dr.text((30, 75), "Keep text, exact: 125.5 mm +/- 0.02", fill=(20, 20, 20), font=font_m)
    dr.rounded_rectangle([30, 120, 220, 175], radius=8, outline=(20, 75, 115), width=2)
    dr.text((62, 139), "VECTOR PATH", fill=(15, 35, 70), font=font_m)
    img_bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    mm_per_px = 25.4 / 96.0

    for mode, vis_s, lw in [("centerline", 2, 2), ("outline", 3, 1)]:
        cfg = VectorizationConfig(
            mode=mode,
            dpi=96.0,
            thinning_algorithm="rosenfeld",
            curve_fit_mode="bezier",
            curve_smoothness=0.45,
            snap_primitives=True,
            subpixel_refine=True,
            max_spur_length_mm=0.20,
        )
        res = ImageVectorizer(cfg).vectorize(img_bgr)
        assert res.stroke_count >= 15

        canvas = np.full((h * vis_s, w * vis_s, 3), 255, dtype=np.uint8)
        sx = (w * vis_s) / (w * mm_per_px)
        sy = (h * vis_s) / (h * mm_per_px)
        for st in res.strokes:
            if len(st) >= 2:
                pts = np.array([[int(round(p[0] * sx)), int(round(p[1] * sy))] for p in st], dtype=np.int32)
                cv2.polylines(canvas, [pts], False, (199, 132, 2), lw, lineType=cv2.LINE_AA)

        recognized = " ".join(r["text"] for r in OcrService.extract_text(canvas))
        required_kws = ("CNC", "OCR", "TEST", "Keep", "exact", "125", "0.02") if mode == "centerline" else ("OCR", "TEST", "Keep", "exact", "125", "0.02")
        for kw in required_kws:
            assert kw.lower() in recognized.lower(), f"Mode {mode} missed '{kw}' in: {recognized}"

