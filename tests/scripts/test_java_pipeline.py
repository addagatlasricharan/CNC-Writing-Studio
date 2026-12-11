import sys
from pathlib import Path
sys.path.insert(0, 'backend')
from app.document_processor.pdf_parser import PdfParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.models.document_schemas import IntermediateDocument, DocumentMetadata
import fitz

pdf_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793554982673_dd75d0e9.pdf")
assets_dir = Path("backend/data_output/test_java_assets")
assets_dir.mkdir(parents=True, exist_ok=True)

parser = PdfParser()
pages = parser.parse(pdf_path, assets_dir)

print(f"Extracted {len(pages)} pages.")
p1 = pages[0]
print(f"Page 1: {len(p1.elements)} elements")
for idx, el in enumerate(p1.elements):
    c = getattr(el, 'content', None) or getattr(el, 'description', '') or getattr(el, 'caption', '')
    print(f"  [{idx:2d}] {el.type:10s} bbox={getattr(el, 'bbox', None)}: {str(c)[:50]}")

int_doc = IntermediateDocument(
    metadata=DocumentMetadata(document_id="JAVA_TEST", filename="java_notes.pdf", source_type="pdf", file_size_bytes=100),
    pages=pages
)

converter = DocumentToPlotterConverter()
res = converter.convert_document(int_doc, DocumentToPlotterOptions(page_number=1))
print(f"Page 1 stroke count: {res.rendered.stroke_count}")
print(f"Page 1 warnings: {res.warnings}")

# Render to PNG
svg_doc = fitz.open(stream=res.svg.svg_content.encode("utf-8"), filetype="svg")
pix = svg_doc[0].get_pixmap(dpi=150)
pix.save("scratch/java_p1_output.png")
print("Saved scratch/java_p1_output.png")

