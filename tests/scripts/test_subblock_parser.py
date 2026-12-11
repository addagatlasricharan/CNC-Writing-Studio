import fitz
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

pdf_path = r'C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274472_1009a9bd.pdf'
doc = fitz.open(pdf_path)

import re
BULLET_REGEX = re.compile(r"^[\*\-\+•◦▪▫–—\u2022\u2023\u25E6\u2043\u2219\uf0b7\uf076\uf0a7\u25c6\u2756\u25aa\u25ab]\s*(.+)$")
NUMBERED_REGEX = re.compile(r"^(\d{1,3}[\.\)]|\(\d{1,3}\))\s+(.+)$")

def parse_page_subblocks(page_idx):
    page = doc[page_idx]
    blocks = page.get_text('dict')['blocks']
    elements = []
    for b in blocks:
        if b.get('type') != 0: continue
        sub_blocks = []
        cur_lines = []
        for line in b.get('lines', []):
            line_parts = []
            line_is_bold = True
            for span in line.get('spans', []):
                txt = span.get('text', '').replace('\xa0', ' ').replace('\xad', '-')
                for pua in ('\uf0b7', '\uf076', '\uf0a7', '\u25c6', '\u2756', '\u25aa', '\u25ab'):
                    txt = txt.replace(pua, '• ')
                line_parts.append(txt)
                if not bool(span.get('flags', 0) & 2 or 'bold' in span.get('font', '').lower()):
                    line_is_bold = False
            l_str = ''.join(line_parts).strip()
            if not l_str: continue
            
            is_h = line_is_bold and len(l_str) < 60 and not l_str.endswith('.') and not BULLET_REGEX.match(l_str)
            if is_h:
                if cur_lines:
                    sub_blocks.append((False, cur_lines))
                    cur_lines = []
                sub_blocks.append((True, [line]))
            else:
                cur_lines.append(line)
        if cur_lines:
            sub_blocks.append((False, cur_lines))
            
        for is_h, sub_lines in sub_blocks:
            sub_texts = []
            for l in sub_lines:
                lp = []
                for s in l['spans']:
                    t = s['text'].replace('\xa0', ' ').replace('\xad', '-')
                    for pua in ('\uf0b7', '\uf076', '\uf0a7', '\u25c6', '\u2756', '\u25aa', '\u25ab'):
                        t = t.replace(pua, '• ')
                    lp.append(t)
                ls = ''.join(lp).strip()
                if ls: sub_texts.append(ls)
                
            sb_x0 = min(l['bbox'][0] for l in sub_lines)
            sb_y0 = min(l['bbox'][1] for l in sub_lines)
            sb_x1 = max(l['bbox'][2] for l in sub_lines)
            sb_y1 = max(l['bbox'][3] for l in sub_lines)
            sb_bbox = [sb_x0, sb_y0, sb_x1, sb_y1]
            
            full_txt = '\n'.join(sub_texts)
            if is_h:
                elements.append(('heading', full_txt, sb_bbox))
            else:
                # check bullet
                b_items = []
                for st in sub_texts:
                    bm = BULLET_REGEX.match(st)
                    if bm: b_items.append(bm.group(1).strip())
                if b_items:
                    elements.append(('list:bullet', b_items, sb_bbox))
                else:
                    elements.append(('paragraph', full_txt, sb_bbox))
                    
    # Sort top to bottom
    elements.sort(key=lambda e: (e[2][1], e[2][0]))
    return elements

for p in [0, 6]:
    print(f"\n=== PAGE {p+1} ===")
    for t, content, bbox in parse_page_subblocks(p):
        print(f"  {t:12s} y={bbox[1]:.1f}-{bbox[3]:.1f}: {str(content)[:60]}")

