import sys
sys.path.insert(0, 'backend')
from app.document_processor.image_parser import ImageParser
from pathlib import Path

parser = ImageParser()
pages = parser.parse(Path('backend/tests/fixtures/sample_scanned.png'), Path('storage/documents/test/assets'))
print("Page count:", len(pages))
page = pages[0]
print(f"Page size: {page.width_mm} x {page.height_mm} mm")
print("Elements count:", len(page.elements))
for i, el in enumerate(page.elements):
    print(f"[{i}] type={el.type}, bbox={getattr(el, 'bbox', None)}")
    if hasattr(el, 'content'):
        print(f"    content={repr(el.content)}")
    if hasattr(el, 'description'):
        print(f"    desc={repr(el.description)}")
    if hasattr(el, 'vector_strokes') and el.vector_strokes:
        print(f"    vector_strokes count={len(el.vector_strokes)}")

