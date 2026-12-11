import docx

doc = docx.Document(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793555019177_23ec17ab.docx")

current_page = 1
pages_elements = {1: []}

for child in doc.element.body:
    tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
    if tag == "p":
        # Check for page break in this paragraph
        has_break = bool(child.xpath('.//w:br[@w:type="page"] or .//w:lastRenderedPageBreak'))
        if has_break and len(pages_elements[current_page]) > 0:
            current_page += 1
            pages_elements[current_page] = []
        p = docx.text.paragraph.Paragraph(child, doc)
        text = p.text.strip()
        if text:
            pages_elements[current_page].append(text[:40])
    elif tag == "tbl":
        pages_elements[current_page].append("TABLE")

print(f"Total pages identified: {len(pages_elements)}")
for pno in range(1, min(10, len(pages_elements) + 1)):
    items = pages_elements[pno]
    print(f"Page {pno:2d}: {len(items)} items | first item: {items[0] if items else 'empty'}")

