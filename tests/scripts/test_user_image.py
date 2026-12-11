import sys
from pathlib import Path
sys.path.insert(0, str(Path("backend").resolve()))
import cv2
from app.document_processor.image_parser import ImageParser
from app.document_processor.ocr_helper import OcrService

img_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793541368347_be860415.png")
print("Exists:", img_path.exists())
img = cv2.imread(str(img_path))
print("Shape:", img.shape)

ocr_res = OcrService.extract_text(img)
print(f"OCR found {len(ocr_res)} texts:")
for i, r in enumerate(ocr_res):
    print(f"  {i}: {r['text']} @ {r['bbox']}")

from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.models.document_schemas import IntermediateDocument, DocumentMetadata

parser = ImageParser()
assets_dir = Path("scratch/test_assets")
pages = parser.parse(img_path, assets_dir)
print(f"Parsed {len(pages)} pages.")
for elem in pages[0].elements:
    print(f"Elem type={elem.type}, bbox={elem.bbox}, content={getattr(elem, 'content', getattr(elem, 'description', getattr(elem, 'diagram_id', '')))}")

doc = IntermediateDocument(
    document_id="test_doc",
    filename="media_1793541368347_be860415.png",
    source_type="image",
    metadata=DocumentMetadata(
        document_id="test_doc",
        filename="media_1793541368347_be860415.png",
        source_type="image",
        file_size_bytes=1000,
        created_at="2026-11-01T00:00:00",
        title="Test Doc",
        page_count=1,
        source_format="png",
        original_page_width_mm=pages[0].width_mm,
        original_page_height_mm=pages[0].height_mm,
    ),
    pages=pages,
)

plotter = DocumentToPlotterConverter()
job = plotter.convert_document(doc, DocumentToPlotterOptions())
print(f"Rendered elements: {job.element_counts}")
with open("scratch/test_output.svg", "w", encoding="utf-8") as f:
    f.write(job.svg.svg_content)
print("SVG written to scratch/test_output.svg")


