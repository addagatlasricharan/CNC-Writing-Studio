import sys
sys.path.insert(0, 'backend')
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.document_processor.image_parser import ImageParser
from app.models.document_schemas import IntermediateDocument, DocumentMetadata
from pathlib import Path

parser = ImageParser()
pages = parser.parse(Path('backend/tests/fixtures/sample_scanned.png'), Path('storage/documents/test_debug/assets'))

meta = DocumentMetadata(
    document_id="DOC_DEBUG",
    filename="sample_scanned.png",
    source_type="image",
    file_size_bytes=1024,
    created_at="2026-11-01T00:00:00",
)
doc = IntermediateDocument(
    document_id="DOC_DEBUG",
    filename="sample_scanned.png",
    source_type="image",
    metadata=meta,
    pages=pages,
)

converter = DocumentToPlotterConverter()
# Let's inspect convert_page step by step
page = doc.pages[0]
print(f"Original page size in mm: {page.width_mm} x {page.height_mm}")
for i, el in enumerate(page.elements):
    bbox = getattr(el, 'bbox', None)
    if bbox:
        # Convert bbox px to mm (0.264 mm/px)
        bbox_mm = [round(v * 0.264, 1) for v in bbox]
        print(f"Element {i} [{el.type}]: original bbox (px)={bbox} -> (mm)={bbox_mm}")
    else:
        print(f"Element {i} [{el.type}]: no bbox")
    if hasattr(el, 'content'):
        print(f"   text: {el.content}")
