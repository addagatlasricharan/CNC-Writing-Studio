import sys
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0, 'backend')
from app.document_processor.pdf_parser import PdfParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.models.document_schemas import IntermediateDocument, DocumentMetadata
import fitz

pdf_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793555098949_8a59d6cb.pdf")
assets_dir = Path("backend/data_output/test_se_assets")

parser = PdfParser()
pages = parser.parse(pdf_path, assets_dir, page_indices=[1]) # Page 2
p2 = pages[0]
print(f"SE Page 2 elements: {len(p2.elements)}")
for i, el in enumerate(p2.elements):
    c = getattr(el, 'content', None) or getattr(el, 'items', None) or getattr(el, 'caption', '')
    b = [round(x, 1) for x in (getattr(el, 'bbox', None) or [])]
    try:
        print(f"[{i:2d}] {el.type:10s} bbox={b} | {str(c)[:60]}")
    except Exception:
        print(f"[{i:2d}] {el.type:10s} bbox={b} | {str(c).encode('ascii', 'replace')[:60]}")

meta = DocumentMetadata(
    document_id="SE_TEST",
    filename="se_notes.pdf",
    source_type="pdf",
    file_size_bytes=100,
    created_at=datetime.now(timezone.utc).isoformat(),
)
int_doc = IntermediateDocument(
    document_id="SE_TEST",
    filename="se_notes.pdf",
    source_type="pdf",
    metadata=meta,
    pages=[p2]
)

converter = DocumentToPlotterConverter()
res = converter.convert_document(int_doc, DocumentToPlotterOptions(page_number=1))
print(f"SE Page 2 stroke count: {res.rendered.stroke_count}")
print(f"Warnings: {res.warnings}")

svg_path = Path("scratch/se_p2_output.svg")
with open(svg_path, "w", encoding="utf-8") as f:
    f.write(res.svg.svg_content)

svg_doc = fitz.open(stream=res.svg.svg_content.encode("utf-8"), filetype="svg")
pix = svg_doc[0].get_pixmap(dpi=150)
png_path = Path("scratch/se_p2_output.png")
pix.save(str(png_path))

# Also render original Page 2
doc = fitz.open(str(pdf_path))
orig_pix = doc[1].get_pixmap(dpi=150)
orig_pix.save("scratch/se_p2_original.png")
print("Saved scratch/se_p2_output.png and scratch/se_p2_original.png")
