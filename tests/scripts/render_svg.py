import re
import cv2
import numpy as np

svg_path = "scratch/test_output.svg"
with open(svg_path, "r", encoding="utf-8") as f:
    svg_txt = f.read()

w_match = re.search(r'width="([\d\.]+)mm"', svg_txt)
h_match = re.search(r'height="([\d\.]+)mm"', svg_txt)
width_mm = float(w_match.group(1)) if w_match else 300.0
height_mm = float(h_match.group(1)) if h_match else 220.0

scale = 5.0
img_w = int(width_mm * scale)
img_h = int(height_mm * scale)
canvas = np.full((img_h, img_w, 3), 255, dtype=np.uint8)

# Polylines
polylines = re.findall(r'<polyline[^>]*points="([^"]+)"', svg_txt)
print(f"Total polylines: {len(polylines)}")
for pl in polylines:
    pts_str = pl.strip().split()
    pts = []
    for p in pts_str:
        if ',' in p:
            x, y = map(float, p.split(','))
            pts.append([int(x * scale), int(y * scale)])
    if len(pts) >= 2:
        pts_np = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_np], isClosed=False, color=(20, 20, 20), thickness=1, lineType=cv2.LINE_AA)

# Lines
lines = re.findall(r'<line[^>]*x1="([\d\.]+)"[^>]*y1="([\d\.]+)"[^>]*x2="([\d\.]+)"[^>]*y2="([\d\.]+)"', svg_txt)
for x1, y1, x2, y2 in lines:
    pt1 = (int(float(x1) * scale), int(float(y1) * scale))
    pt2 = (int(float(x2) * scale), int(float(y2) * scale))
    cv2.line(canvas, pt1, pt2, (40, 40, 40), 1, cv2.LINE_AA)

# Rects (exclude page boundary)
rects = re.findall(r'<rect[^>]*x="([\d\.]+)"[^>]*y="([\d\.]+)"[^>]*width="([\d\.]+)"[^>]*height="([\d\.]+)"', svg_txt)
for x, y, w, h in rects:
    fx, fy, fw, fh = float(x), float(y), float(w), float(h)
    if fw >= width_mm * 0.95 and fh >= height_mm * 0.95:
        continue
    pt1 = (int(fx * scale), int(fy * scale))
    pt2 = (int((fx + fw) * scale), int((fy + fh) * scale))
    cv2.rectangle(canvas, pt1, pt2, (150, 150, 150), 1, cv2.LINE_AA)

cv2.imwrite("scratch/test_rendered_output.png", canvas)
print(f"Saved rendered SVG to scratch/test_rendered_output.png ({img_w}x{img_h})")

