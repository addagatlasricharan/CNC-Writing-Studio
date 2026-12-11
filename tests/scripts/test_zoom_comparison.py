import sys
from pathlib import Path
sys.path.insert(0, str(Path("backend").resolve()))

import cv2
import numpy as np
from PIL import Image

from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig

# Test on 1.jpg
img_path = Path(r"C:\Users\addag\Downloads\CNC\curves\1.jpg")
pil_img = Image.open(str(img_path)).convert("RGB")
img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
h, w = img.shape[:2]

config = VectorizationConfig(
    mode="outline",
    dpi=96.0,
    bezier_epsilon_mm=0.03,
    rdp_epsilon_mm=0.03,
    curve_fit_mode="bezier",
    min_component_area_px=2,
)
vec = ImageVectorizer(config)
res = vec.vectorize(img)

# Unscaled pixel conversion
# mm_per_px = (25.4 / dpi) * scale
scale = res.scale_factor
px_per_mm = (96.0 / 25.4) / scale

# Pick a curved region of interest (e.g. 100x100 px in the center)
# Center:
cx, cy = w // 2, h // 2
crop_w, crop_h = 140, 100
x1 = cx - crop_w // 2
y1 = cy - crop_h // 2
x2 = x1 + crop_w
y2 = y1 + crop_h

# 1. Input crop
crop_orig = img[y1:y2, x1:x2].copy()

# 2. Vector output at original 1x scale
canvas_1x = np.full((h, w, 3), 255, dtype=np.uint8)
for st in res.strokes:
    pts = [[int(round(p[0] * px_per_mm)), int(round(p[1] * px_per_mm))] for p in st]
    if len(pts) >= 2:
        pts_np = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas_1x, [pts_np], False, (0, 0, 0), 1, cv2.LINE_AA)
crop_vec_1x = canvas_1x[y1:y2, x1:x2].copy()

# 3. Vector output at ZOOMED 4x scale (crystal clear)
zoom = 4
zoom_w = crop_w * zoom
zoom_h = crop_h * zoom
canvas_zoom = np.full((zoom_h, zoom_w, 3), 255, dtype=np.uint8)

# Transform each stroke directly into zoom space
for st in res.strokes:
    pts_zoom = []
    for p in st:
        px = p[0] * px_per_mm
        py = p[1] * px_per_mm
        # Map to crop coordinate, then scale by zoom
        zx = (px - x1) * zoom
        zy = (py - y1) * zoom
        pts_zoom.append([int(round(zx)), int(round(zy))])
    if len(pts_zoom) >= 2:
        pts_np = np.array(pts_zoom, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas_zoom, [pts_np], False, (0, 0, 0), 2, cv2.LINE_AA)

# Now, to present side-by-side in a single comparison image with matching height:
# Enlarge crop_orig and crop_vec_1x to match zoom_h
crop_orig_enlarged = cv2.resize(crop_orig, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)
crop_vec_1x_enlarged = cv2.resize(crop_vec_1x, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)

def add_header(img_panel, title):
    header = np.full((40, img_panel.shape[1], 3), 240, dtype=np.uint8)
    cv2.putText(header, title, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    return np.vstack([header, img_panel])

p1 = add_header(crop_orig_enlarged, "1. INPUT (Original Raster - Zoomed)")
p2 = add_header(crop_vec_1x_enlarged, "2. OUTPUT (Vector 1x Scaled)")
p3 = add_header(canvas_zoom, "3. OUTPUT (Vector Zoomed 4x - Crystal Clear)")

sep = np.full((p1.shape[0], 6, 3), 200, dtype=np.uint8)
comparison = np.hstack([p1, sep, p2, sep, p3])

out_file = Path(r"C:\Users\addag\Downloads\CNC\curves\vectorized_output\test_1_zoom_comparison.png")
cv2.imwrite(str(out_file), comparison)
print(f"Saved test comparison: {out_file.name}, shape={comparison.shape}")

