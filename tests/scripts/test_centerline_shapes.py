import sys
sys.path.insert(0, 'backend')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import cv2
from app.document_processor.vectorizer import zhang_suen_thinning, build_clean_skeleton_graph, decompose_skeleton_graph

def test_shape(name, binary_mask):
    skel = zhang_suen_thinning(binary_mask)
    G = build_clean_skeleton_graph(skel)
    strokes = decompose_skeleton_graph(G)
    total_pts = sum(len(s) for s in strokes)
    print(f"=== {name} ===")
    print(f"  Input foreground pixels: {np.sum(binary_mask)}")
    print(f"  Skeleton pixels: {np.sum(skel)}")
    print(f"  Extracted strokes: {len(strokes)}, Total points: {total_pts}")
    for i, s in enumerate(strokes):
        p_start = s[0]
        p_end = s[-1]
        length = sum(np.hypot(s[j+1][0] - s[j][0], s[j+1][1] - s[j][1]) for j in range(len(s)-1))
        print(f"    Stroke {i+1}: {len(s)} pts, length: {length:.2f}px, start: ({p_start[0]:.1f}, {p_start[1]:.1f}), end: ({p_end[0]:.1f}, {p_end[1]:.1f})")

# 1. Filled Rectangle (60 x 30)
rect = np.zeros((100, 100), dtype=np.uint8)
rect[35:65, 20:80] = 1
test_shape("Filled Rectangle (60x30)", rect)

# 2. Filled Square (40 x 40)
sq = np.zeros((100, 100), dtype=np.uint8)
sq[30:70, 30:70] = 1
test_shape("Filled Square (40x40)", sq)

# 3. Filled Circle (r = 25)
circ = np.zeros((100, 100), dtype=np.uint8)
cv2.circle(circ, (50, 50), 25, 1, -1)
test_shape("Filled Circle (r=25)", circ)

# 4. Filled Triangle
tri = np.zeros((100, 100), dtype=np.uint8)
pts = np.array([[50, 20], [20, 80], [80, 80]], np.int32)
cv2.fillPoly(tri, [pts], 1)
test_shape("Filled Triangle", tri)

# 5. Thick line (width 12, length 60)
line = np.zeros((100, 100), dtype=np.uint8)
cv2.line(line, (20, 50), (80, 50), 1, thickness=12)
test_shape("Thick Line (w=12, L=60)", line)

# 6. Branching Y-junction
branch = np.zeros((100, 100), dtype=np.uint8)
cv2.line(branch, (50, 80), (50, 50), 1, thickness=3)
cv2.line(branch, (50, 50), (20, 20), 1, thickness=3)
cv2.line(branch, (50, 50), (80, 20), 1, thickness=3)
test_shape("Branching Y-Junction", branch)

