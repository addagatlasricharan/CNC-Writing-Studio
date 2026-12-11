import cv2, sys
from pathlib import Path
sys.path.insert(0, 'backend')
from app.document_processor.image_parser import ImageParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter
import fitz

img_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793541368347_be860415.png")
assets_dir = Path("backend/data_output/test_image_assets")

# Test custom parser logic
img_bgr = cv2.imread(str(img_path))
h, w = img_bgr.shape[:2]

from app.document_processor.ocr_helper import OcrService
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
from app.models.document_schemas import (
    DocumentPage, HeadingElement, ParagraphElement, DiagramElement
)

ocr_results = OcrService.extract_text(img_bgr)
text_bboxes = [r["bbox"] for r in ocr_results]

parser = ImageParser()
has_diagram, diag_bbox, is_photo = parser.detect_graphics(img_bgr, text_bboxes)
print(f"Detected diagram: {has_diagram}, bbox: {diag_bbox}")

# Check which texts fall inside diag_bbox
inside_diag = []
outside_diag = []
for item in ocr_results:
    tb = item["bbox"]
    if diag_bbox and (tb[0] >= diag_bbox[0] - 10 and tb[1] >= diag_bbox[1] - 10 and
                     tb[2] <= diag_bbox[2] + 10 and tb[3] <= diag_bbox[3] + 10):
        inside_diag.append(item["text"])
    else:
        outside_diag.append(item["text"])

print(f"Inside diagram texts ({len(inside_diag)}): {inside_diag}")
print(f"Outside diagram texts ({len(outside_diag)}): {outside_diag}")

