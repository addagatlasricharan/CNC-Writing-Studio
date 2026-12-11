import os
import sys
import io

sys.path.insert(0, os.path.abspath('backend'))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from pathlib import Path
from app.document_processor.pdf_parser import PdfParser

pdf_path = r'C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274472_1009a9bd.pdf'
parser = PdfParser()
pages = parser.parse(pdf_path, Path(os.path.dirname(pdf_path)))

print(f"Total pages: {len(pages)}")
for p_idx, page in enumerate(pages):
    print(f"\n=== PAGE {p_idx+1} (Elements: {len(page.elements)}) ===")
    for el in page.elements:
        fmt = getattr(el, 'formatting', None)
        pt = getattr(fmt, 'font_size_pt', None) if fmt else None
        bold = getattr(fmt, 'bold', False) if fmt else False
        bbox = getattr(el, 'bbox', None)
        text = getattr(el, 'content', '') or getattr(el, 'items', '') or getattr(el, 'headers', '')
        print(f"  {el.type:10s} [pt={str(pt):4s}, bold={str(bold):5s}, bbox={bbox}]: {str(text)[:60]}")
