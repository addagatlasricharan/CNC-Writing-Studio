import sys
import io
import fitz
from pathlib import Path
from collections import Counter
from app.document_processor.pdf_parser import PdfParser

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

pdf_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274547_68c75203.pdf")
doc_orig = fitz.open(pdf_path)
pages_parsed = PdfParser().parse(pdf_path, assets_dir=Path("backend/data_output/tmp"))

total_orig_words = 0
matched_words = 0

strip_chars = '.,:;()[]"\'•\uf0b7\u2022\uf0e9\uf0ea\uf0eb\uf0f9\uf0fa\uf0fb\uf03d'

for pno in range(len(doc_orig)):
    orig_text = doc_orig[pno].get_text()
    orig_words = [w.strip(strip_chars).lower() for w in orig_text.split() if w.strip(strip_chars)]
    
    parsed_words = []
    for el in pages_parsed[pno].elements:
        if el.type in ("paragraph", "heading"):
            parsed_words.extend([w.strip(strip_chars).lower() for w in el.content.split() if w.strip(strip_chars)])
        elif el.type == "list":
            for itm in el.items:
                parsed_words.extend([w.strip(strip_chars).lower() for w in itm.split() if w.strip(strip_chars)])
        elif el.type == "table":
            for row in el.rows:
                for c in row:
                    parsed_words.extend([w.strip(strip_chars).lower() for w in str(c).split() if w.strip(strip_chars)])
    
    orig_set = set(orig_words)
    parsed_set = set(parsed_words)
    common = orig_set.intersection(parsed_set)
    recall = len(common) / max(1, len(orig_set)) * 100.0
    
    c1, c2 = Counter(orig_words), Counter(parsed_words)
    page_matched = sum(min(c1[w], c2[w]) for w in c1)
    page_total = len(orig_words)
    page_acc = (page_matched / max(1, page_total)) * 100.0
    
    print(f"Page {pno+1:2d}: Orig={page_total:3d} words, Matched={page_matched:3d} words ({page_acc:5.1f}%), Unique vocab recall={recall:5.1f}%")
    total_orig_words += page_total
    matched_words += page_matched

overall_acc = (matched_words / max(1, total_orig_words)) * 100.0
print("=" * 65)
print(f"TOTAL PDF 2 WORD FIDELITY: {matched_words}/{total_orig_words} = {overall_acc:.2f}%")
print("=" * 65)

