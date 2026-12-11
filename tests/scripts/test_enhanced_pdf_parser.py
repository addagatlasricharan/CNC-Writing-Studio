import os
import sys
import io
import fitz

sys.path.insert(0, os.path.abspath('backend'))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

pdf_path = r'C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274472_1009a9bd.pdf'
doc = fitz.open(pdf_path)

def process_page_blocks(page):
    blocks = page.get_text('dict')['blocks']
    text_blocks = []
    for b in blocks:
        if 'lines' not in b:
            continue
        lines_text = []
        is_bold = False
        max_size = 0.0
        for l in b['lines']:
            line_parts = []
            for s in l['spans']:
                t = s['text'].replace('\xa0', ' ').replace('\xad', '-')
                for pua in ('\uf0b7', '\uf076', '\uf0a7', '\u25c6', '\u2756', '\u25aa', '\u25ab'):
                    t = t.replace(pua, '• ')
                line_parts.append(t)
                sz = float(s.get('size', 0))
                if sz > max_size: max_size = sz
                if bool(s.get('flags', 0) & 2 or 'bold' in s.get('font', '').lower()):
                    is_bold = True
            l_str = ''.join(line_parts).strip()
            if l_str:
                lines_text.append(l_str)
        if lines_text:
            text_blocks.append({
                'bbox': list(b['bbox']),
                'lines': lines_text,
                'is_bold': is_bold,
                'max_size': max_size,
            })
            
    # Sort top to bottom
    text_blocks.sort(key=lambda b: (b['bbox'][1], b['bbox'][0]))
    
    # Continuation stitching:
    # If block k starts with lowercase or continuation word, and gap with block k-1 is small (< 10 pt)
    stitched = []
    for tb in text_blocks:
        if not stitched:
            stitched.append(tb)
            continue
        prev = stitched[-1]
        gap_y = tb['bbox'][1] - prev['bbox'][3]
        first_line = tb['lines'][0].strip()
        first_word = first_line.split()[0] if first_line.split() else ''
        
        # Check continuation:
        is_continuation = False
        if 0.0 <= gap_y <= 12.0:
            if first_word and (first_word[0].islower() or first_word.lower() in ('and', 'or', 'the', 'a', 'an', 'to', 'in', 'of', 'for', 'with', 'on', 'at', 'from', 'by', 'called', 'that', 'which', 'is', 'are')):
                is_continuation = True
            elif prev['lines'][-1].endswith('-') and not prev['lines'][-1].endswith(' -'):
                is_continuation = True
                
        if is_continuation:
            # Merge with prev
            prev['lines'].extend(tb['lines'])
            prev['bbox'][2] = max(prev['bbox'][2], tb['bbox'][2])
            prev['bbox'][3] = max(prev['bbox'][3], tb['bbox'][3])
        else:
            stitched.append(tb)
            
    return stitched

for page_idx in range(len(doc)):
    page = doc[page_idx]
    blocks = process_page_blocks(page)
    print(f"\n=== PAGE {page_idx+1} ({len(blocks)} stitched blocks) ===")
    for b_idx, b in enumerate(blocks):
        print(f"  [{b_idx}] y={b['bbox'][1]:.1f}-{b['bbox'][3]:.1f}: {b['lines']}")

