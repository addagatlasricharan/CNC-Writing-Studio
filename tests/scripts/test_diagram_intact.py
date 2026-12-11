import cv2, sys
from pathlib import Path
sys.path.insert(0, 'backend')
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
import fitz

img_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793541368347_be860415.png")
img_bgr = cv2.imread(str(img_path))
# Crop diagram region: [54, 505, 971, 692]
crop = img_bgr[505:692, 54:971]

vec = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
res = vec.vectorize(crop)
print(f"Centerline strokes: {len(res.strokes)}")

# Convert strokes to SVG path
svg_lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 250 55" width="250mm" height="55mm">']
for st in res.strokes:
    if len(st) >= 2:
        d = f"M {st[0][0]:.2f} {st[0][1]:.2f}"
        for pt in st[1:]:
            d += f" L {pt[0]:.2f} {pt[1]:.2f}"
        svg_lines.append(f'<path d="{d}" fill="none" stroke="#1e3a8a" stroke-width="0.35" stroke-linecap="round" stroke-linejoin="round"/>')
svg_lines.append('</svg>')
svg_content = "\n".join(svg_lines)

svg_doc = fitz.open(stream=svg_content.encode("utf-8"), filetype="svg")
pix = svg_doc[0].get_pixmap(dpi=150)
out_path = Path("backend/data_output/test_diagram_intact.png")
pix.save(str(out_path))
print(f"Saved intact diagram to {out_path}")

