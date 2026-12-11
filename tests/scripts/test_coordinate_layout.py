import sys
sys.path.insert(0, 'backend')
from app.document_processor.image_parser import ImageParser
from pathlib import Path

parser = ImageParser()
pages = parser.parse(Path('backend/tests/fixtures/sample_scanned.png'), Path('storage/documents/test_coord/assets'))
page = pages[0]

print(f"Page dimensions: {page.width_mm} x {page.height_mm} mm")
print(f"Elements: {len(page.elements)}")

def get_element_bbox_mm(elem, page):
    bbox = getattr(elem, "bbox", None)
    if not bbox or len(bbox) < 4:
        return None
    x0, y0, x1, y1 = bbox[:4]
    if x1 <= x0 or y1 <= y0:
        return None
    scale = 0.264 if x1 > page.width_mm * 1.5 else 1.0
    return (round(x0 * scale, 2), round(y0 * scale, 2), round((x1 - x0) * scale, 2), round((y1 - y0) * scale, 2))

for i, el in enumerate(page.elements):
    b_mm = get_element_bbox_mm(el, page)
    content = getattr(el, 'content', getattr(el, 'description', ''))
    print(f"[{i}] {el.type:10s} bbox_mm={b_mm} content={repr(content[:35])}")

