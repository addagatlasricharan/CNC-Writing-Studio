import sys
from pathlib import Path
sys.path.insert(0, 'backend')
from app.document_processor.engine import DocumentProcessingEngine
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions

img_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793541368347_be860415.png")
engine = DocumentProcessingEngine()
with open(img_path, 'rb') as f:
    meta = engine.handle_upload('media_test.png', f.read())

int_doc = engine.extract(meta.document_id)
print(f"Extracted doc {int_doc.metadata.document_id}, pages: {len(int_doc.pages)}")
p0 = int_doc.pages[0]
print(f"Page 0 elements: {len(p0.elements)}")
for idx, el in enumerate(p0.elements):
    c = getattr(el, 'content', None) or getattr(el, 'description', '')
    print(f"  [{idx:2d}] {el.type:10s}: {c[:50]} | bbox: {getattr(el, 'bbox', None)}")

converter = DocumentToPlotterConverter()
res = converter.convert_document(int_doc, DocumentToPlotterOptions(page_number=1))
print(f"Rendered strokes: {res.rendered.stroke_count}")
out_svg = Path("scratch/live_pipeline_img_output.svg")
with open(out_svg, 'w', encoding='utf-8') as f:
    f.write(res.svg.svg_content)
print(f"Saved {out_svg}")

