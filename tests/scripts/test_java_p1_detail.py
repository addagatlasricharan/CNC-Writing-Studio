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
assets_dir.mkdir(parents=True, exist_ok=True)

# Parse only first page to be super fast
doc = fitz.open(str(pdf_path))
parser = PdfParser()

# Test parsing page 1 directly using PdfParser internals
p1_elements = parser._parse_single_page(doc, 0, assets_dir)
print(f"Page 1 extracted elements: {len(p1_elements.elements)}")

for idx, el in enumerate(p1_elements.elements):
    c = getattr(el, 'content', None)
    if c is None and hasattr(el, 'items'):
        c = "LIST ITEMS: " + repr(el.items)
    if c is None and hasattr(el, 'description'):
        c = el.description
    if c is None and hasattr(el, 'caption'):
        c = el.caption
    print(f"[{idx:2d}] {el.type:10s} bbox={[round(x,1) for x in (getattr(el, 'bbox', None) or [])]}: {str(c)[:70]}")

