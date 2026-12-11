import sys
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0, 'backend')
from app.document_processor.pdf_parser import PdfParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.models.document_schemas import IntermediateDocument, DocumentMetadata
import fitz

pdf_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793554982673_dd75d0e9.pdf")
assets_dir = Path("backend/data_output/test_java_assets")

parser = PdfParser()
pages = parser.parse(pdf_path, assets_dir, max_pages=1)
p1 = pages[0]
print(f"Page 1: {len(p1.elements)} elements")

meta = DocumentMetadata(
    document_id="JAVA_TEST",
    filename="java_notes.pdf",
    source_type="pdf",
    file_size_bytes=100,
    created_at=datetime.now(timezone.utc).isoformat(),
)
int_doc = IntermediateDocument(
    document_id="JAVA_TEST",
    filename="java_notes.pdf",
    source_type="pdf",
    metadata=meta,
    pages=[p1]
)

converter = DocumentToPlotterConverter()
res = converter.convert_document(int_doc, DocumentToPlotterOptions(page_number=1))
print(f"Page 1 stroke count: {res.rendered.stroke_count}")
print(f"Page 1 warnings: {res.warnings}")

svg_path = Path("scratch/java_p1_output.svg")
with open(svg_path, "w", encoding="utf-8") as f:
    f.write(res.svg.svg_content)
print(f"Saved {svg_path}")

svg_doc = fitz.open(stream=res.svg.svg_content.encode("utf-8"), filetype="svg")
pix = svg_doc[0].get_pixmap(dpi=150)
png_path = Path("scratch/java_p1_output.png")
pix.save(str(png_path))
print(f"Saved {png_path} ({pix.width}x{pix.height})")
