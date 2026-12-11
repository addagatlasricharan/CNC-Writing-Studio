import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "backend"))
sys.path.insert(0, str(root_dir / "tests" / "unit"))

import math
from typing import List, Tuple, Dict, Any
import fitz
from app.renderer.stroke_engine import StrokeEngine

# Refined Cursive Glyph Definitions
# Coordinate System:
# y = 0.0: Ascender / Cap line (for b, d, h, k, l)
# y = 3.0: Intermediate ascender (for t)
# y = 7.0: Waistline / x-height (for a, c, e, i, m, n, o, r, s, u, v, w, x, and ascender shoulders)
# y = 20.0: Baseline
# y = 27.0: Descender line (for g, j, p, q, y, z, f)
# This perfectly matches Hershey Simplex: x-height = 13 units, cap height = 20 units.

REFINED_CURSIVE_GLYPHS: Dict[str, Dict[str, Any]] = {
    'a': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
            # Natural single-stroke Palmer/Spencerian 'a':
            # Upstroke from baseline hook -> oval top -> counter-clockwise oval -> down vertical stem -> baseline exit
            [
                (0.5, 17.5), (2.0, 13.0), (4.5, 7.5), (7.5, 7.5),
                (5.5, 7.0), (3.0, 9.0), (1.8, 13.5), (2.2, 17.5), (4.5, 20.0), (7.0, 20.0), (8.2, 17.5),
                (8.2, 7.5), (8.2, 18.0), (9.0, 20.0), (10.5, 17.5)
            ]
        ]
    },
    'b': {
        'width': 9.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'high_waistline',
        'exit_pt': (9.5, 8.0),
        'strokes': [
            # Ascender loop up to cap line (y=0.0), straight down spine to baseline (y=20.0), rounded bowl, waistline shelf
            [
                (0.5, 17.5), (2.0, 9.0), (4.0, 3.0), (5.0, 0.0), (4.0, 0.0), (2.0, 5.0), (2.0, 18.5),
                (3.5, 20.0), (6.5, 20.0), (8.5, 17.5), (8.5, 11.0), (7.0, 8.0), (9.5, 8.0)
            ]
        ]
    },
    'c': {
        'width': 9.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (9.5, 17.5),
        'strokes': [
            # Gentle upstroke from baseline -> soft rounded crest at waistline -> open bowl -> baseline exit
            [
                (0.5, 17.5), (2.5, 12.0), (5.0, 7.0), (7.2, 7.5), (7.0, 9.0),
                (4.5, 8.2), (2.5, 11.0), (1.8, 15.0), (2.8, 18.5), (5.0, 20.0), (7.8, 20.0), (9.5, 17.5)
            ]
        ]
    },
    'd': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
            # Oval + tall ascender stem to y=0.5, retraced down to baseline hook
            [
                (0.5, 17.5), (2.0, 13.0), (4.5, 7.5), (7.5, 7.5),
                (5.5, 7.0), (3.0, 9.0), (1.8, 13.5), (2.2, 17.5), (4.5, 20.0), (7.0, 20.0), (8.2, 17.5),
                (8.2, 0.5), (8.2, 18.0), (9.0, 20.0), (10.5, 17.5)
            ]
        ]
    },
    'e': {
        'width': 8.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (8.5, 17.5),
        'strokes': [
            # Clean loop up to waistline (y=7.0), crossing over at y=12.5, down to baseline hook
            [
                (0.5, 17.5), (3.5, 11.5), (6.0, 7.0), (7.2, 7.8), (6.5, 10.5),
                (3.5, 12.5), (2.0, 15.0), (3.0, 18.5), (5.5, 20.0), (7.2, 20.0), (8.5, 17.5)
            ]
        ]
    },
    'f': {
        'width': 9.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (9.0, 17.5),
        'strokes': [
            # Ascender loop to y=0.0, long straight spine to descender y=26.5, forward tie loop at baseline, exit
            [
                (0.5, 17.5), (2.0, 9.0), (4.0, 3.0), (5.0, 0.0), (4.0, 0.0), (2.0, 5.0), (2.0, 26.5),
                (3.5, 24.5), (2.0, 20.0), (5.0, 20.0), (9.0, 17.5)
            ]
        ]
    },
    'g': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
            # Oval + descender loop down to y=27.0, crossing baseline up to exit
            [
                (0.5, 17.5), (2.0, 13.0), (4.5, 7.5), (7.5, 7.5),
                (5.5, 7.0), (3.0, 9.0), (1.8, 13.5), (2.2, 17.5), (4.5, 20.0), (7.0, 20.0), (8.2, 17.5),
                (8.2, 7.5), (8.2, 24.0), (6.5, 27.0), (4.0, 26.0), (2.5, 22.0), (5.5, 20.0), (10.5, 17.5)
            ]
        ]
    },
    'h': {
        'width': 11.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (11.0, 17.5),
        'strokes': [
            # Ascender loop, drop to baseline (y=20), arch up to waistline (y=7.0), down to baseline hook
            [
                (0.5, 17.5), (2.0, 9.0), (4.0, 3.0), (5.0, 0.0), (4.0, 0.0), (2.0, 5.0), (2.0, 20.0),
                (2.0, 12.0), (4.5, 7.0), (7.0, 7.0), (8.5, 10.0), (8.5, 18.0), (9.5, 20.0), (11.0, 17.5)
            ]
        ]
    },
    'i': {
        'width': 6.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (6.0, 17.5),
        'strokes': [
            # Clean upward stroke to waistline (y=7.0), retraced down to baseline hook
            [(0.5, 17.5), (2.5, 7.0), (2.5, 18.0), (3.5, 20.0), (6.0, 17.5)]
        ],
        'delayed': [[(2.5, 3.0), (2.5, 4.0)]]
    },
    'j': {
        'width': 7.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (7.0, 17.5),
        'strokes': [
            # Up to waistline (y=7.0), long straight drop to descender loop (y=27.0), crossing baseline to exit
            [(0.5, 17.5), (2.5, 7.0), (2.5, 24.0), (1.0, 27.0), (-1.5, 26.0), (-2.0, 22.5), (0.5, 20.0), (7.0, 17.5)]
        ],
        'delayed': [[(2.5, 3.0), (2.5, 4.0)]]
    },
    'k': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
            [
                (0.5, 17.5), (2.0, 9.0), (4.0, 3.0), (5.0, 0.0), (4.0, 0.0), (2.0, 5.0), (2.0, 20.0),
                (2.0, 12.0), (5.0, 7.0), (6.8, 9.0), (5.0, 12.5), (7.5, 20.0), (10.5, 17.5)
            ]
        ]
    },
    'l': {
        'width': 7.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (7.5, 17.5),
        'strokes': [
            # Ascender loop up to y=0.0, spine down to baseline hook
            [(0.5, 17.5), (2.0, 9.0), (4.0, 3.0), (5.0, 0.0), (4.0, 0.0), (2.5, 5.0), (2.5, 18.0), (3.5, 20.0), (7.5, 17.5)]
        ]
    },
    'm': {
        'width': 15.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (15.0, 17.5),
        'strokes': [
            # Three rhythmic rounded arches reaching waistline y=7.0
            [
                (0.5, 17.5), (2.0, 7.0), (2.0, 20.0), (2.0, 11.0), (4.5, 7.0), (6.5, 10.0), (6.5, 20.0),
                (6.5, 11.0), (9.0, 7.0), (11.5, 10.0), (11.5, 18.0), (12.5, 20.0), (15.0, 17.5)
            ]
        ]
    },
    'n': {
        'width': 11.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (11.0, 17.5),
        'strokes': [
            # Two rhythmic arches reaching waistline y=7.0
            [
                (0.5, 17.5), (2.0, 7.0), (2.0, 20.0), (2.0, 11.0), (5.0, 7.0), (7.5, 10.0),
                (7.5, 18.0), (8.5, 20.0), (11.0, 17.5)
            ]
        ]
    },
    'o': {
        'width': 9.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'high_waistline',
        'exit_pt': (9.5, 8.0),
        'strokes': [
            # Upstroke to oval top -> round oval -> waistline high exit
            [
                (0.5, 17.5), (2.0, 13.0), (4.5, 7.5), (7.5, 7.5),
                (5.5, 7.0), (3.0, 9.0), (1.8, 13.5), (2.2, 17.5), (4.5, 20.0), (7.0, 20.0), (8.2, 17.5),
                (8.2, 10.0), (7.0, 7.5), (9.5, 8.0)
            ]
        ]
    },
    'p': {
        'width': 10.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.0, 17.5),
        'strokes': [
            # Up to waistline (y=7.0), long drop to descender y=26.5, re-ascend to bowl and hook
            [
                (0.5, 17.5), (2.5, 7.0), (2.5, 26.5), (2.5, 11.0), (5.0, 7.0),
                (7.5, 9.0), (7.5, 14.5), (5.5, 19.5), (2.5, 19.5), (5.5, 20.0), (10.0, 17.5)
            ]
        ]
    },
    'q': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
            [
                (0.5, 17.5), (2.0, 13.0), (4.5, 7.5), (7.5, 7.5),
                (5.5, 7.0), (3.0, 9.0), (1.8, 13.5), (2.2, 17.5), (4.5, 20.0), (7.0, 20.0), (8.2, 17.5),
                (8.2, 7.5), (8.2, 26.5), (10.5, 23.5), (8.2, 20.0), (10.5, 17.5)
            ]
        ]
    },
    'r': {
        'width': 8.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (8.5, 17.5),
        'strokes': [
            # Spencerian/Palmer shoulder: up to waistline (y=7.0), small peak, shoulder, down to hook
            [(0.5, 17.5), (2.0, 7.0), (3.5, 6.5), (6.0, 7.5), (6.0, 11.0), (6.0, 18.0), (7.0, 20.0), (8.5, 17.5)]
        ]
    },
    's': {
        'width': 8.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (8.0, 17.5),
        'strokes': [
            # Up to waistline (y=7.0), curved spine around bowl, tie at baseline, hook
            [(0.5, 17.5), (3.0, 7.0), (5.0, 7.0), (6.5, 9.5), (5.0, 14.5), (2.5, 18.5), (2.0, 20.0), (4.5, 20.0), (8.0, 17.5)]
        ]
    },
    't': {
        'width': 7.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (7.5, 17.5),
        'strokes': [
            # Graceful height: starts at y=3.0 (between waistline 7 and ascender 0), down to baseline hook
            [(0.5, 17.5), (3.0, 3.0), (3.0, 18.0), (4.0, 20.0), (7.5, 17.5)]
        ],
        'delayed': [[(1.0, 7.0), (5.5, 7.0)]]  # Waistline crossbar
    },
    'u': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
            # Two clean undercurves at waistline y=7.0
            [(0.5, 17.5), (2.5, 7.0), (2.5, 18.0), (4.5, 20.0), (6.5, 20.0), (7.5, 17.0), (7.5, 7.0), (7.5, 18.0), (8.5, 20.0), (10.5, 17.5)]
        ]
    },
    'v': {
        'width': 9.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'high_waistline',
        'exit_pt': (9.0, 8.0),
        'strokes': [
            [(0.5, 17.5), (2.0, 7.0), (2.0, 17.5), (4.0, 20.0), (6.0, 20.0), (7.5, 15.0), (7.5, 8.0), (9.0, 8.0)]
        ]
    },
    'w': {
        'width': 13.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'high_waistline',
        'exit_pt': (13.5, 8.0),
        'strokes': [
            [
                (0.5, 17.5), (2.0, 7.0), (2.0, 17.5), (4.0, 20.0), (5.5, 16.0), (5.5, 7.0),
                (5.5, 17.5), (7.5, 20.0), (9.5, 16.0), (9.5, 8.0), (13.5, 8.0)
            ]
        ]
    },
    'x': {
        'width': 9.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (9.0, 17.5),
        'strokes': [
            [(0.5, 17.5), (3.0, 7.0), (7.0, 20.0), (9.0, 17.5)]
        ],
        'delayed': [[(7.0, 7.0), (3.0, 20.0)]]
    },
    'y': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
            [
                (0.5, 17.5), (2.5, 7.0), (2.5, 17.5), (4.5, 20.0), (6.5, 20.0), (7.5, 17.0), (7.5, 7.0),
                (7.5, 24.0), (6.0, 27.0), (3.0, 26.0), (1.5, 22.0), (4.5, 20.0), (10.5, 17.5)
            ]
        ]
    },
    'z': {
        'width': 8.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (8.5, 17.5),
        'strokes': [
            [
                (0.5, 17.5), (2.0, 7.0), (6.0, 7.0), (2.5, 17.5), (4.5, 17.5),
                (5.5, 24.0), (3.5, 27.0), (1.0, 26.0), (0.0, 22.5), (3.0, 20.0), (8.5, 17.5)
            ]
        ]
    }
}

print("REFINED_CURSIVE_GLYPHS defined successfully!")

from app.renderer.stroke_engine import StrokeEngine

def render_refined_word(word: str, scale: float = 0.225, x_start: float = 20.0, y_base: float = 28.0):
    engine = StrokeEngine()
    x_cursor = x_start
    
    strokes: List[List[Tuple[float, float]]] = []
    active_stroke: List[Tuple[float, float]] = []
    delayed_accents: List[List[Tuple[float, float]]] = []
    
    prev_glyph = None
    prev_ch = None
    connection_log = []
    
    for ch in word:
        glyph = REFINED_CURSIVE_GLYPHS.get(ch)
        if not glyph:
            continue
            
        glyph_x = x_cursor
        body_pts = glyph['strokes'][0]
        
        # Convert glyph points to mm
        glyph_mm = [
            (round(glyph_x + gx * scale, 3), round(y_base + (gy - 20.0) * scale, 3))
            for gx, gy in body_pts
        ]
        
        # Evaluate connection
        can_connect = False
        reason = ""
        
        if prev_glyph is not None and active_stroke:
            p_exit = active_stroke[-1]
            p_entry = glyph_mm[0]
            dx = p_entry[0] - p_exit[0]
            dy = p_entry[1] - p_exit[1]
            
            prev_exit_type = prev_glyph.get('exit_type', 'baseline')
            curr_entry_type = glyph.get('entry_type', 'baseline_up')
            
            # Connection Safety Rule 1: High exit to baseline entry incompatible
            if prev_exit_type == 'high_waistline' and curr_entry_type == 'baseline_up':
                can_connect = False
                reason = "High exit to baseline entry incompatible (plunge artifact) -> Pen Lift"
            elif dx < -0.01:
                can_connect = False
                reason = "Backward flow -> Pen Lift"
            elif math.hypot(dx, dy) > 8.0 * scale:
                can_connect = False
                reason = "Excessive connector length -> Pen Lift"
            else:
                # Valid connection
                can_connect = True
                reason = "Valid natural cursive join"
                
        if can_connect:
            # Connect seamlessly into active stroke
            # If tiny gap between exit and entry (dx ~ 0.5 units), bridge with a smooth midpoint
            p_exit = active_stroke[-1]
            p_entry = glyph_mm[0]
            mid_pt = (round(0.5 * (p_exit[0] + p_entry[0]), 3), round(0.5 * (p_exit[1] + p_entry[1]), 3))
            active_stroke.append(mid_pt)
            active_stroke.extend(glyph_mm[1:])
            connection_log.append(f"{prev_ch}->{ch}: CONNECTED ({reason})")
        else:
            if active_stroke:
                # Smooth the completed stroke
                smoothed = engine._smooth_stroke(active_stroke, scale)
                strokes.append(smoothed)
            active_stroke = list(glyph_mm)
            if prev_glyph is not None:
                connection_log.append(f"{prev_ch}->{ch}: PEN LIFT ({reason})")
                
        prev_glyph = glyph
        prev_ch = ch
        
        # Collect delayed accents
        if 'delayed' in glyph:
            for acc in glyph['delayed']:
                acc_mm = [
                    (round(glyph_x + ax * scale, 3), round(y_base + (ay - 20.0) * scale, 3))
                    for ax, ay in acc
                ]
                delayed_accents.append(acc_mm)
                
        x_cursor += glyph['width'] * scale
        
    if active_stroke:
        smoothed = engine._smooth_stroke(active_stroke, scale)
        strokes.append(smoothed)
        
    for acc in delayed_accents:
        # Crossbars and dots: straight or smoothed
        if len(acc) >= 3:
            strokes.append(engine._smooth_stroke(acc, scale))
        else:
            strokes.append(acc)
            
    return strokes, x_cursor, connection_log

def test_cat():
    strokes, x_end, log = render_refined_word('cat')
    print("cat rendered successfully. Strokes:", len(strokes))
    for l in log:
        print(" ", l)

if __name__ == '__main__':
    test_cat()
