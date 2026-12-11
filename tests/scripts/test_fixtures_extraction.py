import sys
sys.path.insert(0, 'backend')
from pathlib import Path
from app.document_processor.engine import DocumentProcessingEngine
from app.models.document_schemas import DocumentExtractRequest

engine = DocumentProcessingEngine()
fixtures_dir = Path("backend/tests/fixtures")

# 1. Test TXT
print("Testing TXT fixture...")
meta_txt = engine.handle_upload("sample.txt", (fixtures_dir / "sample.txt").read_bytes())
doc_txt = engine.extract(meta_txt.document_id)
print(f"TXT elements: {[e.type for e in doc_txt.pages[0].elements]}")

# 2. Test DOCX
print("\nTesting DOCX fixture...")
meta_docx = engine.handle_upload("sample.docx", (fixtures_dir / "sample.docx").read_bytes())
doc_docx = engine.extract(meta_docx.document_id)
print(f"DOCX elements: {[e.type for e in doc_docx.pages[0].elements]}")

# 3. Test PDF
print("\nTesting PDF fixture...")
meta_pdf = engine.handle_upload("sample.pdf", (fixtures_dir / "sample.pdf").read_bytes())
doc_pdf = engine.extract(meta_pdf.document_id)
print(f"PDF pages: {len(doc_pdf.pages)}, page 1 elements: {[e.type for e in doc_pdf.pages[0].elements]}")

# 4. Test Scanned Image
print("\nTesting Scanned Image fixture...")
meta_img = engine.handle_upload("sample_scanned.png", (fixtures_dir / "sample_scanned.png").read_bytes())
doc_img = engine.extract(meta_img.document_id)
print(f"Image elements: {[e.type for e in doc_img.pages[0].elements]}")

