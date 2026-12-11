import sys
from pathlib import Path
sys.path.insert(0, 'backend')
from app.document_processor.image_parser import ImageParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter
from app.models.document_schemas import IntermediateDocument, DocumentMetadata

img_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793541368347_be860415.png")
assets_dir = Path("backend/data_output/test_image_assets")
parser = ImageParser()
pages = parser.parse(img_path, assets_dir)
page = pages[0]
print(f"Page size: {page.width_mm} x {page.height_mm} mm")
print(f"Element count: {len(page.elements)}")
for idx, el in enumerate(page.elements):
    bbox = getattr(el, 'bbox', None)
    content = getattr(el, 'content', None) or getattr(el, 'description', None) or getattr(el, 'caption', None)
    short_content = (content[:60] if content else "").replace("\n", " ")
    print(f"[{idx:2d}] {el.type.upper():10s} | bbox: {bbox} | {short_content}")
