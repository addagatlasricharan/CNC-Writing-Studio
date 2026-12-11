import sys
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0, 'backend')
from app.document_processor.engine import DocumentProcessingEngine
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
import fitz

img_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793541368347_be860415.png")
engine = DocumentProcessingEngine()

with open(img_path, 'rb') as f:
    meta = engine.handle_upload('test_benchmark_image.png', f.read())

int_doc = engine.extract(meta.document_id)
print(f"Extracted {len(int_doc.pages)} page(s) with {len(int_doc.pages[0].elements)} elements.")
p0 = int_doc.pages[0]
for idx, el in enumerate(p0.elements):
    c = getattr(el, 'content', None) or getattr(el, 'description', '')
    print(f"  [{idx:2d}] {el.type:10s} bbox={[round(x,1) for x in (getattr(el, 'bbox', None) or [])]}: {str(c)[:60]}")

converter = DocumentToPlotterConverter()
res = converter.convert_document(int_doc, DocumentToPlotterOptions(page_number=1))
print(f"Stroke count: {res.rendered.stroke_count}")
print(f"Warnings: {res.warnings}")

svg_path = Path("scratch/benchmark_image_final.svg")
with open(svg_path, 'w', encoding='utf-8') as f:
    f.write(res.svg.svg_content)

svg_doc = fitz.open(stream=res.svg.svg_content.encode("utf-8"), filetype="svg")
pix = svg_doc[0].get_pixmap(dpi=150)
png_path = Path("scratch/benchmark_image_final.png")
pix.save(str(png_path))
print(f"Saved {png_path} ({pix.width}x{pix.height})")

