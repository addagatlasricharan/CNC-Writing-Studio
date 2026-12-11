import docx, cv2, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, 'backend')
from app.document_processor.ocr_helper import OcrService
from app.models.document_schemas import (
    DocumentPage, HeadingElement, ParagraphElement, ListElement, TableElement, ImageElement, DocumentElement
)

docx_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793555019177_23ec17ab.docx")
assets_dir = Path("backend/data_output/test_docx_assets")
assets_dir.mkdir(parents=True, exist_ok=True)

doc = docx.Document(docx_path)
page_w_mm, page_h_mm = 210.0, 297.0
usable_h_mm = 250.0

pages = []
cur_elements = []
cur_h = 0.0
cur_list = []
cur_list_type = None

def flush_list():
    global cur_list, cur_list_type
    if cur_list and cur_list_type:
        cur_elements.append(ListElement(type="list", list_type=cur_list_type, items=list(cur_list)))
        cur_list = []
        cur_list_type = None

def push_page():
    global cur_elements, cur_h
    flush_list()
    if not cur_elements:
        return
    p = DocumentPage(
        page_number=len(pages)+1,
        width_pt=page_w_mm * 72.0 / 25.4,
        height_pt=page_h_mm * 72.0 / 25.4,
        width_mm=page_w_mm,
        height_mm=page_h_mm,
        elements=list(cur_elements),
        has_scanned_content=False,
        text_density=1.0,
    )
    pages.append(p)
    cur_elements = []
    cur_h = 0.0

handled_rids = set()
img_counter = 1

for child in doc.element.body:
    tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
    if tag == "p":
        has_break = bool(child.xpath('.//w:br[@w:type="page"] or .//w:lastRenderedPageBreak'))
        if has_break and cur_elements:
            push_page()

        p = docx.text.paragraph.Paragraph(child, doc)
        full_text = OcrService.normalize_pua_and_symbols(p.text.strip())

        # Check inline images
        for run in p.runs:
            r_ids = run._r.xpath(".//a:blip/@r:embed")
            for rid in r_ids:
                if rid in doc.part.rels and rid not in handled_rids:
                    rel = doc.part.rels[rid]
                    if getattr(rel, 'is_external', False):
                        continue
                    handled_rids.add(rid)
                    blob = rel.target_part.blob
                    nparr = np.frombuffer(blob, np.uint8)
                    dec = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if dec is None:
                        continue
                    ih, iw = dec.shape[:2]
                    # If tiny inline symbol, skip standalone element
                    if iw <= 40 and ih <= 32:
                        continue
                    fname = f"docx_img_{img_counter}.png"
                    cv2.imwrite(str(assets_dir / fname), dec)
                    # Detect if diagram
                    is_diag = bool(np.mean(cv2.cvtColor(dec, cv2.COLOR_BGR2GRAY) < 240) > 0.02)
                    img_elem = ImageElement(
                        type="image",
                        image_id=f"IMG_{img_counter}",
                        file_path=str(assets_dir / fname),
                        width_mm=min(150.0, iw * 0.264),
                        height_mm=min(100.0, ih * 0.264),
                        is_diagram=is_diag,
                        caption=f"Embedded Graphic {img_counter}",
                    )
                    img_counter += 1
                    elem_h = min(80.0, max(25.0, img_elem.height_mm))
                    if cur_h + elem_h > usable_h_mm and cur_elements:
                        push_page()
                    cur_elements.append(img_elem)
                    cur_h += elem_h

        if not full_text:
            continue

        is_heading = bool(p.style and "heading" in p.style.name.lower()) or (full_text.isupper() and len(full_text) < 70)
        elem_h = 14.0 if is_heading else max(5.0, len(full_text.splitlines()) * 5.5 + 2.0)
        if cur_h + elem_h > usable_h_mm and cur_elements:
            push_page()

        if is_heading:
            flush_list()
            cur_elements.append(HeadingElement(type="heading", content=full_text, level=1))
        else:
            flush_list()
            cur_elements.append(ParagraphElement(type="paragraph", content=full_text))
        cur_h += elem_h

    elif tag == "tbl":
        table = docx.table.Table(child, doc)
        headers = []
        rows = []
        for r_idx, row in enumerate(table.rows):
            row_data = [c.text.strip() for c in row.cells]
            if not any(row_data):
                continue
            if r_idx == 0:
                headers = row_data
            else:
                rows.append(row_data)
        if headers or rows:
            flush_list()
            tbl_h = max(10.0, len(rows) * 7.0 + 8.0)
            if cur_h + tbl_h > usable_h_mm and cur_elements:
                push_page()
            cur_elements.append(TableElement(type="table", headers=headers, rows=rows))
            cur_h += tbl_h

push_page()
print(f"Total paginated pages: {len(pages)}")
for pno in range(1, min(6, len(pages)+1)):
    page = pages[pno-1]
    print(f"Page {pno}: {len(page.elements)} elements")

