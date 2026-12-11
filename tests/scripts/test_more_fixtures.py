import sys
sys.path.insert(0, 'backend')
from pathlib import Path
from app.document_processor.engine import DocumentProcessingEngine

engine = DocumentProcessingEngine()
fixtures_dir = Path("backend/tests/fixtures")

# 5. Multi-page Table PDF
print("Testing Multi-page Table PDF...")
meta_mp = engine.handle_upload("multi_page_table.pdf", (fixtures_dir / "multi_page_table.pdf").read_bytes())
doc_mp = engine.extract(meta_mp.document_id)
print(f"Multi-page PDF pages: {len(doc_mp.pages)}")
for p in doc_mp.pages:
    print(f"  Page {p.page_number} elements: {[e.type for e in p.elements]}")

# 6. Diagram Only Image
print("\nTesting Diagram Only Image...")
meta_diag = engine.handle_upload("sample_diagram_only.png", (fixtures_dir / "sample_diagram_only.png").read_bytes())
doc_diag = engine.extract(meta_diag.document_id)
print(f"Diagram image elements: {[e.type for e in doc_diag.pages[0].elements]}")

