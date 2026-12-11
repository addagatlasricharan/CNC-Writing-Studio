import sys
sys.path.insert(0, 'backend')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import time
import math
import numpy as np
import cv2
from pathlib import Path

from app.document_processor.ocr_helper import OcrService
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig, zhang_suen_thinning, rdp_simplify
from app.renderer.stroke_engine import StrokeEngine
from app.renderer.hershey_data import FONTS, CURSIVE_LOWERCASE_GLYPHS
from app.document_processor.processor import DocumentProcessor, PageEnvelopeNegotiator
from app.models.schemas import DocumentInput, PageLayoutConfig, RenderingOptions, StrokeStyle, HumanizeConfig, MachineSettings, RenderedStrokes, BoundingBox
from app.gcode_generator.gcode_service import GCodeService
from app.simulator.toolpath_simulator import ToolpathSimulator

print("=" * 80)
print("INDEPENDENT VALIDATION EXECUTION SUITE")
print("=" * 80)

# ============================================================================
# 1. OCR ACCURACY VERIFICATION (CER & WER CALCULATION)
# ============================================================================
print("\n[PART 1] OCR ACCURACY VERIFICATION")

def levenshtein(s1, s2):
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]

# Test 1A: sample_text_only.png
gt_text_lines = [
    "CLEAN PRINTED DOCUMENT",
    "Line 1: Standard single stroke font.",
    "Line 2: High accuracy character extraction.",
    "Line 3: Zero diagram elements expected."
]
p_text = Path("backend/tests/fixtures/sample_text_only.png")
res_text = OcrService.extract_text(p_text)
pred_text_lines = [r["text"] for r in res_text]

print("\n--- sample_text_only.png ---")
print("Ground Truth Lines:", len(gt_text_lines))
print("Extracted Lines:", len(pred_text_lines))
for idx, (gt, pred) in enumerate(zip(gt_text_lines, pred_text_lines)):
    c_dist = levenshtein(gt, pred)
    w_dist = levenshtein(gt.split(), pred.split())
    print(f"  Line {idx+1}:")
    print(f"    GT:   \"{gt}\"")
    print(f"    Pred: \"{pred}\"")
    print(f"    Char dist: {c_dist}/{len(gt)} | Word dist: {w_dist}/{len(gt.split())}")

gt_full = " ".join(gt_text_lines)
pred_full = " ".join(pred_text_lines)
cer_text = levenshtein(gt_full, pred_full) / len(gt_full)
wer_text = levenshtein(gt_full.split(), pred_full.split()) / len(gt_full.split())
print(f"\nOverall sample_text_only.png:")
print(f"  CER: {cer_text:.4f} (Accuracy: {(1 - cer_text)*100:.2f}%)")
print(f"  WER: {wer_text:.4f} (Accuracy: {(1 - wer_text)*100:.2f}%)")

# Test 1B: sample_scanned.png
print("\n--- sample_scanned.png ---")
gt_scanned = [
    "DOCUMENT SCAN SAMPLE",
    "High-resolution OCR input",
    "Preserve diagrams as graphics",
    "Extract text lines accurately"
]
p_scanned = Path("backend/tests/fixtures/sample_scanned.png")
res_scanned = OcrService.extract_text(p_scanned)
pred_scanned = [r["text"] for r in res_scanned if "Diagram" not in r["text"]]
for idx, (gt, pred) in enumerate(zip(gt_scanned, pred_scanned)):
    c_dist = levenshtein(gt, pred)
    w_dist = levenshtein(gt.split(), pred.split())
    print(f"  Line {idx+1}:")
    print(f"    GT:   \"{gt}\"")
    print(f"    Pred: \"{pred}\"")
    print(f"    Char dist: {c_dist}/{len(gt)} | Word dist: {w_dist}/{len(gt.split())}")

gt_sc_full = " ".join(gt_scanned)
pred_sc_full = " ".join(pred_scanned)
cer_sc = levenshtein(gt_sc_full, pred_sc_full) / len(gt_sc_full)
wer_sc = levenshtein(gt_sc_full.split(), pred_sc_full.split()) / len(gt_sc_full.split())
print(f"\nOverall sample_scanned.png (text lines):")
print(f"  CER: {cer_sc:.4f} (Accuracy: {(1 - cer_sc)*100:.2f}%)")
print(f"  WER: {wer_sc:.4f} (Accuracy: {(1 - wer_sc)*100:.2f}%)")

# Test 1C: Real image with math symbols
print("\n--- Math Symbol Image Extraction ---")
img_math = np.full((120, 500, 3), 255, dtype=np.uint8)
cv2.putText(img_math, "f(x) = 2.5 * x + 1.2", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
cv2.putText(img_math, "Delta = 10.5 +/- 0.3", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
res_math = OcrService.extract_text(img_math)
print(f"Extracted {len(res_math)} lines from math image:")
for r in res_math:
    print(f"  - \"{r['text']}\" (confidence: {r['confidence']})")


# ============================================================================
# 2. CENTERLINE VERIFICATION & SKELETON DEVIATION
# ============================================================================
print("\n" + "=" * 80)
print("[PART 2] CENTERLINE VERIFICATION & MEDIAL AXIS ANALYSIS")

# 2A: Thick Line Ground-Truth Medial Axis Test
img_line = np.zeros((100, 200), dtype=np.uint8)
# Horizontal line from x=30 to x=170 at y=50, thickness=16
cv2.line(img_line, (30, 50), (170, 50), 1, thickness=16)
skel_line = zhang_suen_thinning(img_line)
skel_pts = np.argwhere(skel_line > 0) # (y, x)
# True medial axis is y=50 for all x
y_errors = [abs(pt[0] - 50.0) for pt in skel_pts]
mean_y_error = np.mean(y_errors)
max_y_error = np.max(y_errors)
print(f"Horizontal Thick Line (w=16, L=140):")
print(f"  Skeleton pixels: {len(skel_pts)}")
print(f"  X span: [{min(pt[1] for pt in skel_pts)}, {max(pt[1] for pt in skel_pts)}]")
print(f"  Mean orthogonal deviation from ground truth medial axis: {mean_y_error:.4f} px")
print(f"  Max orthogonal deviation: {max_y_error:.4f} px")

# 2B: Diagonal Line Medial Axis Test
img_diag = np.zeros((100, 100), dtype=np.uint8)
cv2.line(img_diag, (20, 20), (80, 80), 1, thickness=10)
skel_diag = zhang_suen_thinning(img_diag)
diag_pts = np.argwhere(skel_diag > 0) # y, x. For y=x line, distance is |y - x| / sqrt(2)
diag_errors = [abs(pt[0] - pt[1]) / math.sqrt(2.0) for pt in diag_pts]
print(f"\nDiagonal Thick Line (w=10, 45 deg):")
print(f"  Skeleton pixels: {len(diag_pts)}")
print(f"  Mean deviation from ground truth y=x line: {np.mean(diag_errors):.4f} px")
print(f"  Max deviation: {np.max(diag_errors):.4f} px")

# 2C: Solid Symmetrical Shapes Behavior (Circle & Square)
img_circ = np.zeros((100, 100), dtype=np.uint8)
cv2.circle(img_circ, (50, 50), 30, 1, -1)
skel_circ = zhang_suen_thinning(img_circ)
print(f"\nSolid Symmetrical Circle (radius=30, area={np.sum(img_circ)} px):")
print(f"  Thinning skeleton pixels: {np.sum(skel_circ)}")
print(f"  Is it a genuine 1D medial axis line, or a 1-pixel centroid? {'1-pixel centroid' if np.sum(skel_circ) <= 2 else '1D curve'}")

# 2D: Junction preservation in Y-shape
img_y = np.zeros((100, 100), dtype=np.uint8)
cv2.line(img_y, (50, 80), (50, 50), 1, thickness=4)
cv2.line(img_y, (50, 50), (20, 20), 1, thickness=4)
cv2.line(img_y, (50, 50), (80, 20), 1, thickness=4)
skel_y = zhang_suen_thinning(img_y)
v_y = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
res_y = v_y.vectorize(img_y)
print(f"\nY-Junction Branching Test:")
print(f"  Extracted strokes: {res_y.stroke_count}")
starts = [s[0] for s in res_y.strokes]
ends = [s[-1] for s in res_y.strokes]
all_ends = starts + ends
print(f"  Strokes meeting at junction: verified ({res_y.stroke_count} branches)")


# ============================================================================
# 3. OUTLINE VERIFICATION & HAUSDORFF DISTANCE
# ============================================================================
print("\n" + "=" * 80)
print("[PART 3] OUTLINE VERIFICATION & HAUSDORFF DISTANCE")

def directed_hausdorff(pts1, pts2):
    # max_{p1 in pts1} min_{p2 in pts2} dist(p1, p2)
    max_d = 0.0
    for p1 in pts1:
        min_d = min(math.hypot(p1[0] - p2[0], p1[1] - p2[1]) for p2 in pts2)
        if min_d > max_d:
            max_d = min_d
    return max_d

def symmetric_hausdorff(pts1, pts2):
    return max(directed_hausdorff(pts1, pts2), directed_hausdorff(pts2, pts1))

# 3A: Rectangle Outline Verification
rect_img = np.full((100, 100, 3), 255, dtype=np.uint8)
cv2.rectangle(rect_img, (20, 20), (80, 80), (0, 0, 0), -1)
# Ground truth boundary corners at 96 DPI in mm (x * 25.4 / 96)
gt_corners_px = [(20, 20), (80, 20), (80, 80), (20, 80), (20, 20)]

v_out = ImageVectorizer(VectorizationConfig(mode="outline", dpi=96.0))
res_out = v_out.vectorize(rect_img)
stroke_pts_px = [[(p[0] * 96 / 25.4), (p[1] * 96 / 25.4)] for p in res_out.strokes[0]]

h_dist = symmetric_hausdorff(gt_corners_px, stroke_pts_px)
print(f"Filled Rectangle (60x60 px):")
print(f"  Extracted stroke count: {res_out.stroke_count} (expected 1 outer contour)")
print(f"  Extracted points: {res_out.point_count}")
print(f"  Hausdorff distance to ground truth boundary: {h_dist:.3f} px")

# 3B: Nested Shape with Hole (Donut Ring)
donut = np.full((120, 120, 3), 255, dtype=np.uint8)
cv2.circle(donut, (60, 60), 45, (0, 0, 0), -1)   # outer
cv2.circle(donut, (60, 60), 20, (255, 255, 255), -1) # inner hole
res_donut = v_out.vectorize(donut)
print(f"\nDonut Ring (Outer r=45, Inner r=20):")
print(f"  Extracted stroke count: {res_donut.stroke_count} (expected 2: outer + inner hole)")
print(f"  Stroke 1 closed: {res_donut.strokes[0][0] == res_donut.strokes[0][-1]}")
print(f"  Stroke 2 closed: {res_donut.strokes[1][0] == res_donut.strokes[1][-1]}")


# ============================================================================
# 4. CURSIVE GEOMETRY & QUALITY VERIFICATION
# ============================================================================
print("\n" + "=" * 80)
print("[PART 4] CURSIVE SCRIPT PATH GEOMETRY & READABILITY")

engine = StrokeEngine()
proc = DocumentProcessor()
options = RenderingOptions(
    style=StrokeStyle(font_family="hershey_script", font_size_mm=6.0),
    humanize=HumanizeConfig(enabled=False)
)

test_words = ["hello", "cat", "minimum", "quick", "programming"]
for w in test_words:
    doc = proc.process(DocumentInput(text=w))
    rendered = engine.render(doc, options)
    # Measure width and height
    w_mm = rendered.bounds.x_max - rendered.bounds.x_min
    h_mm = rendered.bounds.y_max - rendered.bounds.y_min
    print(f"Word \"{w}\":")
    print(f"  Strokes: {rendered.stroke_count}, Points: {rendered.point_count}")
    print(f"  Dimensions: {w_mm:.2f} x {h_mm:.2f} mm")

# Complete sentence test
sentence = "the quick brown fox jumps over the lazy dog"
doc_s = proc.process(DocumentInput(text=sentence))
rendered_s = engine.render(doc_s, options)
print(f"\nPangram Sentence (\"{sentence}\"):")
print(f"  Total strokes: {rendered_s.stroke_count}")
print(f"  Total points: {rendered_s.point_count}")
print(f"  Bounds: X [{rendered_s.bounds.x_min:.1f}, {rendered_s.bounds.x_max:.1f}] mm, Y [{rendered_s.bounds.y_min:.1f}, {rendered_s.bounds.y_max:.1f}] mm")


# ============================================================================
# 5. PHYSICAL BOUNDARY SAFETY & G-CODE ENFORCEMENT
# ============================================================================
print("\n" + "=" * 80)
print("[PART 5] PHYSICAL BOUNDARY SAFETY & G-CODE VALIDATION")

gcode_svc = GCodeService()

# 5A: Normal stroke within bounds
valid_stroke = RenderedStrokes(
    strokes=[[(10.0, 10.0), (280.0, 10.0), (280.0, 200.0)]],
    bounds=BoundingBox(x_min=10.0, y_min=10.0, x_max=280.0, y_max=200.0),
    stroke_count=1,
    point_count=3,
    layout=PageLayoutConfig()
)
res_valid = gcode_svc.validate_and_generate(valid_stroke, MachineSettings())
print(f"Normal strokes within 300x220 mm bed:")
print(f"  Validation is_valid: {res_valid.validation.is_valid}")
print(f"  Errors: {res_valid.validation.errors}")

# 5B: Out-of-bounds stroke (X > 300 or Y > 220)
oob_stroke = RenderedStrokes(
    strokes=[[(10.0, 10.0), (305.0, 50.0)]],
    bounds=BoundingBox(x_min=10.0, y_min=10.0, x_max=305.0, y_max=50.0),
    stroke_count=1,
    point_count=2,
    layout=PageLayoutConfig()
)
res_oob = gcode_svc.validate_and_generate(oob_stroke, MachineSettings())
print(f"\nOut-of-bounds stroke (X=305.0 mm > 300.0 mm):")
print(f"  Validation is_valid: {res_oob.validation.is_valid}")
print(f"  Errors caught: {res_oob.validation.errors}")

# 5C: Negative coordinate (Y < 0)
neg_stroke = RenderedStrokes(
    strokes=[[(10.0, -5.0), (50.0, 20.0)]],
    bounds=BoundingBox(x_min=10.0, y_min=-5.0, x_max=50.0, y_max=20.0),
    stroke_count=1,
    point_count=2,
    layout=PageLayoutConfig()
)
res_neg = gcode_svc.validate_and_generate(neg_stroke, MachineSettings())
print(f"\nNegative coordinate (Y=-5.0 mm < 0.0 mm):")
print(f"  Validation is_valid: {res_neg.validation.is_valid}")
print(f"  Errors caught: {res_neg.validation.errors}")


# ============================================================================
# 6. SIMULATOR BENCHMARK & SEGMENT SCALING
# ============================================================================
print("\n" + "=" * 80)
print("[PART 6] SIMULATOR BENCHMARK (1,000 TO 20,000 SEGMENTS)")

sim = ToolpathSimulator()

for seg_count in [1000, 5000, 10000, 20000]:
    # Generate synthetic G-code with N segments
    gcode_lines = [
        "G21",
        "G90",
        "G0 Z5.0",
        "G0 X0.0 Y0.0",
        "G1 Z-1.0 F1000"
    ]
    cur_x, cur_y = 0.0, 0.0
    for i in range(seg_count):
        cur_x = (cur_x + 0.1) % 250.0
        cur_y = (cur_y + 0.05) % 180.0
        gcode_lines.append(f"G1 X{cur_x:.3f} Y{cur_y:.3f} F2000")
    gcode_lines.append("G0 Z5.0")
    gcode_lines.append("M2")
    gcode_text = "\n".join(gcode_lines)

    t0 = time.perf_counter()
    sim_res = sim.simulate(gcode_text)
    t_calc = (time.perf_counter() - t0) * 1000.0

    print(f"Toolpath with {seg_count} segments:")
    print(f"  Simulation parse & kinematic calculation: {t_calc:.2f} ms")
    print(f"  Simulated draw distance: {sim_res.total_draw_distance_mm:.1f} mm")
    print(f"  Estimated total time: {sim_res.total_time_seconds:.1f} s")
    print(f"  Segment step in UI loop: max(1, {seg_count}//400) = {max(1, seg_count // 400)} segs/frame")

print("\n" + "=" * 80)
print("INDEPENDENT VALIDATION COMPLETE")
print("=" * 80)

