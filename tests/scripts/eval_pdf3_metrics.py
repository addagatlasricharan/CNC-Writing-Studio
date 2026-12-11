import sys
import io
import fitz
import cv2
import numpy as np
from pathlib import Path
from collections import Counter
from app.document_processor.pdf_parser import PdfParser
from app.document_processor.ocr_helper import OcrService

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

pdf_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274613_e1773b80.pdf")
doc = fitz.open(pdf_path)
pages_parsed = PdfParser().parse(pdf_path, assets_dir=Path("backend/data_output/tmp"))

total_orig_words = 0
matched_words = 0
strip_chars = '.,:;()[]"\'•\uf0b7\u2022'

print(f"=== EVALUATING PDF 3 ({len(doc)} pages) ===")

for pno in range(len(doc)):
    page = doc[pno]
    pix = page.get_pixmap(dpi=200)
    img_np = cv2.imdecode(np.frombuffer(pix.tobytes("png"), np.uint8), cv2.IMREAD_COLOR)
    raw_ocr = OcrService.extract_text(img_np)
    gt_words = []
    for r in raw_ocr:
        for w in r["text"].split():
            clean_w = w.strip(strip_chars).lower()
            if clean_w:
                gt_words.append(clean_w)
                
    parsed_words = []
    for el in pages_parsed[pno].elements:
        if el.type in ("paragraph", "heading"):
            for w in el.content.split():
                clean_w = w.strip(strip_chars).lower()
                if clean_w:
                    parsed_words.append(clean_w)
        elif el.type == "list":
            for itm in el.items:
                for w in itm.split():
                    clean_w = w.strip(strip_chars).lower()
                    if clean_w:
                        parsed_words.append(clean_w)
                        
    c_gt = Counter(gt_words)
    c_parsed = Counter(parsed_words)
    page_total = len(gt_words)
    page_matched = sum(min(c_gt[w], c_parsed[w]) for w in c_gt)
    acc = (page_matched / max(1, page_total)) * 100.0
    
    total_orig_words += page_total
    matched_words += page_matched
    print(f"Page {pno+1:2d}: GroundTruth={page_total:3d} words, Extracted={len(parsed_words):3d} words, Matched={page_matched:3d} ({acc:5.1f}%)")

overall = (matched_words / max(1, total_orig_words)) * 100.0
print("=" * 65)
print(f"TOTAL PDF 3 WORD MATCH: {matched_words}/{total_orig_words} = {overall:.2f}%")
print("=" * 65)

