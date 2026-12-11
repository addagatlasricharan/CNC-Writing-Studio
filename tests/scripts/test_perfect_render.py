import cv2, sys
from pathlib import Path
sys.path.insert(0, 'backend')
from app.document_processor.image_parser import ImageParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter
from app.document_processor.ocr_helper import OcrService
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
from app.models.document_schemas import (
    DocumentPage, HeadingElement, ParagraphElement, DiagramElement, IntermediateDocument, DocumentMetadata
)
import fitz

img_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793541368347_be860415.png")
assets_dir = Path("backend/data_output/test_image_assets")

img_bgr = cv2.imread(str(img_path))
h, w = img_bgr.shape[:2]
width_mm = round(w * 0.264, 1)
height_mm = round(h * 0.264, 1)

ocr_results = OcrService.extract_text(img_bgr)
text_bboxes = [r["bbox"] for r in ocr_results]

parser = ImageParser()
has_diagram, diag_bbox, is_photo = parser.detect_graphics(img_bgr, text_bboxes)

dbbox = diag_bbox or [0.0, 0.0, float(w), float(h)]
dw_mm = round((dbbox[2] - dbbox[0]) * 0.264, 1)
dh_mm = round((dbbox[3] - dbbox[1]) * 0.264, 1)

x0 = max(0, int(dbbox[0]))
y0 = max(0, int(dbbox[1]))
x1 = min(w, int(dbbox[2]))
y1 = min(h, int(dbbox[3]))
diag_crop = img_bgr[y0:y1, x0:x1]

# Vectorize diagram intact with centerline
vec = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
vec_res = vec.vectorize(diag_crop)

offset_x_mm = round(x0 * 0.264, 3)
offset_y_mm = round(y0 * 0.264, 3)
translated_strokes = []
for st in vec_res.strokes:
    translated_strokes.append([(round(p[0] + offset_x_mm, 3), round(p[1] + offset_y_mm, 3)) for p in st])

diag_elem = DiagramElement(
    type="diagram",
    diagram_id="DIAG_1",
    file_path=str(img_path),
    description=f"Technical Diagram / Graphic ({dw_mm} x {dh_mm} mm)",
    width_mm=dw_mm,
    height_mm=dh_mm,
    bbox=dbbox,
    vector_strokes=translated_strokes,
    vectorization_mode="centerline",
)

# Detect bullet dots
bullet_dots = []
gray_for_dots = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
edges_for_dots = cv2.Canny(gray_for_dots, 50, 150)
dot_contours, _ = cv2.findContours(edges_for_dots, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
for dc in dot_contours:
    dx, dy, dcw, dch = cv2.boundingRect(dc)
    if 5 <= dcw <= 20 and 5 <= dch <= 20 and 0.5 <= (dcw / dch) <= 2.0:
        bullet_dots.append((dx, dy, dcw, dch))

raw_elements = [(dbbox[1], dbbox[0], diag_elem)]

for idx, item in enumerate(ocr_results):
    tb = item["bbox"]
    # If text is inside diagram, skip independent text element (it is already in diagram vector strokes)
    if diag_bbox and (tb[0] >= diag_bbox[0] - 10 and tb[1] >= diag_bbox[1] - 10 and
                     tb[2] <= diag_bbox[2] + 10 and tb[3] <= diag_bbox[3] + 10):
        continue

    text = item["text"]
    conf = item["confidence"]
    bbox = item["bbox"]

    is_heading = (idx == 0 and len(text) < 70) or (text.isupper() and len(text) < 50) or text.startswith(("1.", "2.", "3."))
    if is_heading:
        level = 1 if idx == 0 else 2
        elem = HeadingElement(
            type="heading",
            content=text,
            level=level,
            bbox=bbox,
            ocr_confidence=conf,
            ocr_corrected=False,
        )
    else:
        ty_mid = (bbox[1] + bbox[3]) / 2.0
        matching_dot = None
        for b_dot in bullet_dots:
            if b_dot[0] < bbox[0] and (bbox[0] - b_dot[0]) <= 45 and abs((b_dot[1] + b_dot[3] / 2.0) - ty_mid) <= 15:
                matching_dot = b_dot
                break
        if matching_dot and not text.startswith(("•", "-", "*")):
            text = f"• {text}"
            bbox = [float(matching_dot[0]), bbox[1], bbox[2], bbox[3]]

        elem = ParagraphElement(
            type="paragraph",
            content=text,
            bbox=bbox,
            ocr_confidence=conf,
            ocr_corrected=False,
        )

    raw_elements.append((bbox[1], bbox[0], elem))

ordered_elements = [item[2] for item in sorted(raw_elements, key=lambda x: (x[0], x[1]))]

page = DocumentPage(
    page_number=1,
    width_pt=w * 0.75,
    height_pt=h * 0.75,
    width_mm=width_mm,
    height_mm=height_mm,
    elements=ordered_elements,
    has_scanned_content=True,
    text_density=0.8,
)

converter = DocumentToPlotterConverter()
res = converter.convert_page(page=page, doc_id="test_doc", filename="test.png", source_type="image")
print(f"Stroke count: {res.rendered.stroke_count}")

# Render to PNG
svg_doc = fitz.open(stream=res.svg.svg_content.encode("utf-8"), filetype="svg")
pix = svg_doc[0].get_pixmap(dpi=150)
out_path = Path("backend/data_output/test_perfect_render.png")
pix.save(str(out_path))
print(f"Saved perfect render to {out_path}")

