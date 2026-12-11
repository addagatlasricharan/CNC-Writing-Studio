import sys
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0, 'backend')
sys.path.insert(0, '.')
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.models.document_schemas import IntermediateDocument, DocumentMetadata
import fitz

# Load the paginated pages from test_docx_advanced_parser
from scratch.test_docx_advanced_parser import pages

p1 = pages[0]
print(f"DOCX Page 1 elements: {len(p1.elements)}")
for i, el in enumerate(p1.elements[:10]):
    c = getattr(el, 'content', None) or getattr(el, 'headers', None) or getattr(el, 'caption', '')
    print(f"  [{i:2d}] {el.type:10s}: {str(c)[:50]}")

meta = DocumentMetadata(
    document_id="DOCX_TEST",
    filename="experiments.docx",
    source_type="docx",
    file_size_bytes=100,
    created_at=datetime.now(timezone.utc).isoformat(),
)
int_doc = IntermediateDocument(
    document_id="DOCX_TEST",
    filename="experiments.docx",
    source_type="docx",
    metadata=meta,
    pages=[p1]
)

converter = DocumentToPlotterConverter()
res = converter.convert_document(int_doc, DocumentToPlotterOptions(page_number=1))
print(f"DOCX Page 1 stroke count: {res.rendered.stroke_count}")
print(f"Warnings: {res.warnings}")

svg_path = Path("scratch/docx_p1_output.svg")
with open(svg_path, "w", encoding="utf-8") as f:
    f.write(res.svg.svg_content)

svg_doc = fitz.open(stream=res.svg.svg_content.encode("utf-8"), filetype="svg")
pix = svg_doc[0].get_pixmap(dpi=150)
png_path = Path("scratch/docx_p1_output.png")
pix.save(str(png_path))
print(f"Saved {png_path} ({pix.width}x{pix.height})")
