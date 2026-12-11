import fitz
import sys
import io
import re

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

pdf_path = r'C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274472_1009a9bd.pdf'
doc = fitz.open(pdf_path)

BULLET_REGEX = re.compile(r"^[\*\-\+•◦▪▫–—\u2022\u2023\u25E6\u2043\u2219\uf0b7\uf076\uf0a7\u25c6\u2756\u25aa\u25ab]\s*(.+)$")
NUMBERED_REGEX = re.compile(r"^(\d{1,3}[\.\)]|\(\d{1,3}\))\s+(.+)$")

def parse_page(page):
    blocks = page.get_text('dict')['blocks']
    raw_elements = []
    
    for b in blocks:
        if b.get('type') != 0: continue
        sub_blocks = []
        cur_lines = []
        for line in b.get('lines', []):
            line_parts = []
            line_is_bold = True
            for span in line.get('spans', []):
                t = span.get('text', '').replace('\xa0', ' ').replace('\xad', '-')
                for pua in ('\uf0b7', '\uf076', '\uf0a7', '\u25c6', '\u2756', '\u25aa', '\u25ab'):
                    t = t.replace(pua, '• ')
                line_parts.append(t)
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
            
        for is_h, s_lines in sub_blocks:
            s_texts = []
            max_sz = 0.0
            for l in s_lines:
                lp = []
                for s in l['spans']:
                    t = s.get('text', '').replace('\xa0', ' ').replace('\xad', '-')
                    for pua in ('\uf0b7', '\uf076', '\uf0a7', '\u25c6', '\u2756', '\u25aa', '\u25ab'):
                        t = t.replace(pua, '• ')
                    lp.append(t)
                    if s.get('size', 0) > max_sz: max_sz = s.get('size', 0)
                ls = ''.join(lp).strip()
                if ls: s_texts.append(ls)
            if not s_texts: continue
            
            sb_x0 = min(l['bbox'][0] for l in s_lines)
            sb_y0 = min(l['bbox'][1] for l in s_lines)
            sb_x1 = max(l['bbox'][2] for l in s_lines)
            sb_y1 = max(l['bbox'][3] for l in s_lines)
            sb_bbox = [sb_x0, sb_y0, sb_x1, sb_y1]
            
            if is_h:
                raw_elements.append({
                    'type': 'heading',
                    'content': '\n'.join(s_texts),
                    'bbox': sb_bbox,
                    'size': max_sz,
                })
            else:
                # Bullet or numbered
                b_items = []
                cur_b = None
                for st in s_texts:
                    bm = BULLET_REGEX.match(st)
                    if bm:
                        if cur_b: b_items.append(cur_b)
                        cur_b = bm.group(1).strip()
                    elif cur_b is not None:
                        cur_b += ' ' + st.strip()
                if cur_b: b_items.append(cur_b)
                
                if b_items:
                    raw_elements.append({
                        'type': 'list:bullet',
                        'items': b_items,
                        'bbox': sb_bbox,
                        'size': max_sz,
                    })
                else:
                    raw_elements.append({
                        'type': 'paragraph',
                        'content': ' '.join(s_texts),
                        'bbox': sb_bbox,
                        'size': max_sz,
                    })
                    
    # Sort by reading order (y0, x0)
    raw_elements.sort(key=lambda e: (e['bbox'][1], e['bbox'][0]))
    
    # Merge indented continuation lines into preceding bullet or paragraph
    merged = []
    for elem in raw_elements:
        if not merged:
            merged.append(elem)
            continue
        prev = merged[-1]
        gap = elem['bbox'][1] - prev['bbox'][3]
        if elem['type'] == 'paragraph' and 0.0 <= gap <= 14.0:
            words = elem['content'].split()
            first_w = words[0] if words else ''
            # Check continuation
            is_cont = first_w and (first_w[0].islower() or first_w.lower() in ('and', 'or', 'the', 'a', 'to', 'in', 'of', 'for', 'buffer', 'contents', 'are'))
            if is_cont:
                if prev['type'] == 'list:bullet':
                    prev['items'][-1] += ' ' + elem['content']
                    prev['bbox'][2] = max(prev['bbox'][2], elem['bbox'][2])
                    prev['bbox'][3] = max(prev['bbox'][3], elem['bbox'][3])
                    continue
                elif prev['type'] == 'paragraph':
                    prev['content'] += ' ' + elem['content']
                    prev['bbox'][2] = max(prev['bbox'][2], elem['bbox'][2])
                    prev['bbox'][3] = max(prev['bbox'][3], elem['bbox'][3])
                    continue
        merged.append(elem)
    return merged

for p in range(len(doc)):
    elems = parse_page(doc[p])
    print(f"\n=== PAGE {p+1} ({len(elems)} elements) ===")
    for el in elems:
        c = el.get('content') or el.get('items')
        print(f"  {el['type']:12s} y={el['bbox'][1]:.1f}-{el['bbox'][3]:.1f}: {str(c)[:65]}")

