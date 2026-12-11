import sys
from pathlib import Path
sys.path.insert(0, 'backend')
from app.document_processor.image_parser import ImageParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter
import fitz

img_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793541368347_be860415.png")
assets_dir = Path("backend/data_output/test_image_assets")
parser = ImageParser()
pages = parser.parse(img_path, assets_dir)
print(f"Page count: {len(pages)}")
print(f"Elements count: {len(pages[0].elements)}")
for idx, el in enumerate(pages[0].elements):
    c = getattr(el, 'content', None) or getattr(el, 'description', None)
    short_c = (c[:55] if c else "").replace("\n", " ")
    print(f"[{idx:2d}] {el.type.upper():10s} | {short_c}")

converter = DocumentToPlotterConverter()
res = converter.convert_page(page=pages[0], doc_id="doc_test", filename="test.png", source_type="image")
print(f"Rendered stroke count: {res.rendered.stroke_count}")

svg_doc = fitz.open(stream=res.svg.svg_content.encode("utf-8"), filetype="svg")
pix = svg_doc[0].get_pixmap(dpi=150)
out_path = Path("backend/data_output/test_image_end_to_end.png")
pix.save(str(out_path))
print(f"Saved to {out_path}")

