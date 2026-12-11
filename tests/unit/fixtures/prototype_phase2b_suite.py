import math
from pathlib import Path
import fitz
from PIL import Image

# 1. Complete Cursive Glyph Geometry (0 cap/ascender, 10 waistline, 20 baseline, 27 descender)
CURSIVE_GLYPHS = {
    'a': {
        'width': 10.5,
        'entry': (1.0, 11.0),
        'exit': (10.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 10.5), (8.5, 18.5), (9.0, 20.0), (10.5, 18.0)]
        ]
    },
    'b': {
        'width': 9.5,
        'entry': (0.5, 18.0),
        'exit': (9.5, 11.0),
        'exit_type': 'high',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.0, 6.0), (2.0, 18.5), (3.5, 20.0), (6.5, 20.0), (8.5, 17.5), (8.5, 13.0), (7.0, 11.0), (9.5, 11.0)]
        ]
    },
    'c': {
        'width': 9.0,
        'entry': (1.0, 11.5),
        'exit': (9.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(2.0, 13.0), (3.5, 10.5), (6.5, 10.5), (8.0, 12.0), (7.5, 13.5), (4.5, 12.5), (2.0, 14.5), (2.0, 17.5), (4.0, 20.0), (7.5, 20.0), (9.0, 18.0)]
        ]
    },
    'd': {
        'width': 10.5,
        'entry': (1.0, 11.0),
        'exit': (10.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 1.0), (8.5, 18.5), (9.0, 20.0), (10.5, 18.0)]
        ]
    },
    'e': {
        'width': 8.5,
        'entry': (0.5, 18.0),
        'exit': (8.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (3.5, 13.5), (6.5, 10.5), (7.5, 11.5), (6.5, 13.5), (3.0, 14.5), (2.0, 16.5), (3.5, 20.0), (6.5, 20.0), (8.5, 18.0)]
        ]
    },
    'f': {
        'width': 9.0,
        'entry': (0.5, 18.0),
        'exit': (9.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.0, 7.0), (2.0, 26.5), (3.5, 24.5), (2.0, 20.0), (5.0, 20.0), (9.0, 18.0)]
        ]
    },
    'g': {
        'width': 10.5,
        'entry': (1.0, 11.0),
        'exit': (10.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 10.5), (8.5, 24.0), (7.0, 27.0), (4.0, 26.0), (2.5, 22.0), (5.5, 20.0), (10.5, 18.0)]
        ]
    },
    'h': {
        'width': 11.0,
        'entry': (0.5, 18.0),
        'exit': (11.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.0, 6.0), (2.0, 20.0), (2.0, 14.0), (4.5, 10.5), (7.0, 10.5), (8.5, 13.0), (8.5, 18.5), (9.5, 20.0), (11.0, 18.0)]
        ]
    },
    'i': {
        'width': 6.0,
        'entry': (0.5, 18.0),
        'exit': (6.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.5, 11.0), (2.5, 18.5), (3.5, 20.0), (6.0, 18.0)]
        ],
        'delayed': [[(2.5, 4.5), (2.5, 5.5)]]
    },
    'j': {
        'width': 7.0,
        'entry': (0.5, 18.0),
        'exit': (7.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.5, 11.0), (2.5, 24.0), (1.0, 27.0), (-1.5, 26.0), (-2.0, 22.5), (0.5, 20.0), (7.0, 18.0)]
        ],
        'delayed': [[(2.5, 4.5), (2.5, 5.5)]]
    },
    'k': {
        'width': 10.5,
        'entry': (0.5, 18.0),
        'exit': (10.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.0, 6.0), (2.0, 20.0), (2.0, 14.0), (5.5, 10.5), (7.0, 12.0), (5.0, 15.0), (8.0, 20.0), (10.5, 18.0)]
        ]
    },
    'l': {
        'width': 7.5,
        'entry': (0.5, 18.0),
        'exit': (7.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.5, 6.0), (2.5, 18.5), (3.5, 20.0), (7.5, 18.0)]
        ]
    },
    'm': {
        'width': 15.0,
        'entry': (0.5, 18.0),
        'exit': (15.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (2.0, 20.0), (2.0, 14.0), (4.5, 10.5), (6.5, 13.0), (6.5, 20.0), (6.5, 14.0), (9.0, 10.5), (11.5, 13.0), (11.5, 18.5), (12.5, 20.0), (15.0, 18.0)]
        ]
    },
    'n': {
        'width': 11.0,
        'entry': (0.5, 18.0),
        'exit': (11.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (2.0, 20.0), (2.0, 14.0), (5.0, 10.5), (7.5, 13.0), (7.5, 18.5), (8.5, 20.0), (11.0, 18.0)]
        ]
    },
    'o': {
        'width': 9.5,
        'entry': (1.0, 11.0),
        'exit': (9.5, 11.0),
        'exit_type': 'high',
        'strokes': [
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 17.5), (8.5, 12.5), (7.0, 10.5), (9.5, 11.0)]
        ]
    },
    'p': {
        'width': 10.0,
        'entry': (0.5, 18.0),
        'exit': (10.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.5, 11.0), (2.5, 26.5), (2.5, 14.0), (5.0, 10.5), (7.5, 12.0), (7.5, 16.5), (5.5, 19.5), (2.5, 19.5), (5.5, 20.0), (10.0, 18.0)]
        ]
    },
    'q': {
        'width': 10.5,
        'entry': (1.0, 11.0),
        'exit': (10.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 10.5), (8.5, 26.5), (10.5, 23.5), (8.5, 20.0), (10.5, 18.0)]
        ]
    },
    'r': {
        'width': 8.5,
        'entry': (0.5, 18.0),
        'exit': (8.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.0, 10.5), (4.0, 10.0), (6.0, 10.5), (6.0, 14.0), (6.0, 18.5), (7.0, 20.0), (8.5, 18.0)]
        ]
    },
    's': {
        'width': 8.0,
        'entry': (0.5, 18.0),
        'exit': (8.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (3.0, 10.5), (5.0, 10.5), (6.5, 12.5), (5.0, 16.0), (2.5, 18.5), (2.0, 20.0), (4.5, 20.0), (8.0, 18.0)]
        ]
    },
    't': {
        'width': 7.5,
        'entry': (0.5, 18.0),
        'exit': (7.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (3.0, 4.0), (3.0, 18.5), (4.0, 20.0), (7.5, 18.0)]
        ],
        'delayed': [[(1.0, 8.5), (6.0, 8.5)]]
    },
    'u': {
        'width': 10.5,
        'entry': (0.5, 18.0),
        'exit': (10.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.5, 11.0), (2.5, 18.0), (4.5, 20.0), (6.5, 20.0), (7.5, 17.5), (7.5, 11.0), (7.5, 18.5), (8.5, 20.0), (10.5, 18.0)]
        ]
    },
    'v': {
        'width': 9.0,
        'entry': (0.5, 18.0),
        'exit': (9.0, 11.0),
        'exit_type': 'high',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (2.0, 18.0), (4.0, 20.0), (6.0, 20.0), (7.5, 16.0), (7.5, 11.0), (9.0, 11.0)]
        ]
    },
    'w': {
        'width': 13.5,
        'entry': (0.5, 18.0),
        'exit': (13.5, 11.0),
        'exit_type': 'high',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (2.0, 18.0), (4.0, 20.0), (6.0, 16.0), (6.0, 11.0), (6.0, 18.0), (8.0, 20.0), (11.0, 16.0), (11.0, 11.0), (13.5, 11.0)]
        ]
    },
    'x': {
        'width': 9.0,
        'entry': (0.5, 18.0),
        'exit': (9.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (3.0, 10.5), (7.0, 20.0), (9.0, 18.0)]
        ],
        'delayed': [[(7.0, 10.5), (3.0, 20.0)]]
    },
    'y': {
        'width': 10.5,
        'entry': (0.5, 18.0),
        'exit': (10.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.5, 11.0), (2.5, 18.0), (4.5, 20.0), (6.5, 20.0), (7.5, 17.5), (7.5, 11.0), (7.5, 24.0), (6.0, 27.0), (3.0, 26.0), (1.5, 22.0), (4.5, 20.0), (10.5, 18.0)]
        ]
    },
    'z': {
        'width': 8.5,
        'entry': (0.5, 18.0),
        'exit': (8.5, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (6.0, 11.0), (2.5, 18.0), (4.5, 18.0), (5.5, 24.0), (3.5, 27.0), (1.0, 26.0), (0.0, 22.5), (3.0, 20.0), (8.5, 18.0)]
        ]
    }
}

# 2. Geometric Connection Safety Engine
def validate_and_generate_ligature(p_start, p_end, prev_exit_type, curr_entry_type, scale):
    dx = p_end[0] - p_start[0]
    dy = p_end[1] - p_start[1]
    
    # Check 1: Horizontal distance validity (no backward jump, no excessive gap)
    max_dx = 5.0 * scale
    if dx <= 0.05 * scale or dx > max_dx:
        return False, []  # Unsuitable -> Fallback to pen lift!
        
    # Check 2: Vertical jump compatibility
    if prev_exit_type == 'high':
        # High exit: start is near y=10. End should be near y=10..12
        if abs(p_start[1] - p_end[1]) > 4.0 * scale:
            # Excessive vertical delta for a high connector -> Pen lift
            return False, []
        # Smooth waistline horizontal bridge
        cp1 = (p_start[0] + dx * 0.4, p_start[1] + 0.2 * scale)
        cp2 = (p_end[0] - dx * 0.4, p_end[1] + 0.2 * scale)
    else:
        # Baseline exit: start is near y=18..20. End rises to y=10..12
        cp1 = (p_start[0] + dx * 0.35, p_start[1] - 0.2 * scale)
        cp2 = (p_end[0] - dx * 0.35, p_end[1] + 0.4 * scale)
        
    # Subdivide ligature into 4 smooth interpolation points
    pts = []
    for step in range(1, 5):
        t = step / 4.0
        u = 1.0 - t
        u2 = u * u
        t2 = t * t
        lx = (u**3)*p_start[0] + 3*u2*t*cp1[0] + 3*u*t2*cp2[0] + (t**3)*p_end[0]
        ly = (u**3)*p_start[1] + 3*u2*t*cp1[1] + 3*u*t2*cp2[1] + (t**3)*p_end[1]
        pts.append((round(lx, 3), round(ly, 3)))
        
    return True, pts

def render_cursive_word(word, scale=0.25, x_start=20.0, y_base=30.0):
    cap_height = 20.0
    x_cursor = x_start
    
    strokes = []
    current_word_stroke = []
    delayed_accents = []
    
    prev_glyph = None
    prev_exit_pt = None
    
    connection_log = []
    
    for ch in word:
        g = CURSIVE_GLYPHS.get(ch)
        if not g:
            # Fallback
            continue
            
        glyph_x = x_cursor
        body = g['strokes'][0]
        
        # Scale to mm
        mm_body = []
        for gx, gy in body:
            px = glyph_x + gx * scale
            py = y_base + (gy - cap_height) * scale
            mm_body.append((round(px, 3), round(py, 3)))
            
        p_entry = mm_body[0]
        p_exit = mm_body[-1]
        
        if prev_glyph is not None and prev_exit_pt is not None:
            # Attempt validated ligature
            can_connect, ligature_pts = validate_and_generate_ligature(
                prev_exit_pt, p_entry, prev_glyph['exit_type'], g['entry'], scale
            )
            
            if can_connect:
                # Merge into continuous stroke
                current_word_stroke.extend(ligature_pts)
                current_word_stroke.extend(mm_body[1:])
                connection_log.append(f'{prev_ch}->{ch}: CONNECTED (dx={p_entry[0]-prev_exit_pt[0]:.2f}mm)')
            else:
                # Safety fallback: Pen lift
                strokes.append(current_word_stroke)
                current_word_stroke = list(mm_body)
                connection_log.append(f'{prev_ch}->{ch}: PEN LIFT (Safety validation triggered)')
        else:
            current_word_stroke.extend(mm_body)
            
        prev_glyph = g
        prev_ch = ch
        prev_exit_pt = mm_body[-1]
        
        # Collect delayed accents (dots & crossbars)
        if 'delayed' in g:
            for acc in g['delayed']:
                mm_acc = []
                for ax, ay in acc:
                    px = glyph_x + ax * scale
                    py = y_base + (ay - cap_height) * scale
                    mm_acc.append((round(px, 3), round(py, 3)))
                delayed_accents.append(mm_acc)
                
        x_cursor += g['width'] * scale
        
    if current_word_stroke:
        strokes.append(current_word_stroke)
        
    # Append delayed accents
    strokes.extend(delayed_accents)
    return strokes, x_cursor, connection_log

print('Cursive Engine with Connection Safety compiled successfully!')

