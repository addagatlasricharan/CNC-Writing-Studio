"""
Genuine Cursive Handwriting Glyph Definitions & Connection Engine for CNC Plotting.
Stage 1: Complete Lowercase Cursive Font (a-z).

Grid System:
- y = 0.0:  Cap line / Full ascender line (b, d, h, k, l)
- y = 3.0:  Intermediate ascender line (t)
- y = 7.0:  Waistline / x-height (a, c, e, i, m, n, o, r, s, u, v, w, x, and arches/shoulders)
- y = 20.0: Baseline (reference plane for all letters)
- y = 27.0: Descender line (g, j, p, q, y, z, f)
"""

import math
from typing import Dict, Any, List, Tuple, Optional

CURSIVE_LOWERCASE_GLYPHS: Dict[str, Dict[str, Any]] = {
    'a': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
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
            [(0.5, 17.5), (3.0, 3.0), (3.0, 18.0), (4.0, 20.0), (7.5, 17.5)]
        ],
        'delayed': [[(1.0, 7.0), (5.5, 7.0)]]
    },
    'u': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 17.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 17.5),
        'strokes': [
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

class CursiveConnectionSafety:
    @staticmethod
    def can_connect(
        prev_glyph: Dict[str, Any],
        curr_glyph: Dict[str, Any],
        p_exit: Tuple[float, float],
        p_entry: Tuple[float, float],
        scale: float
    ) -> Tuple[bool, str]:
        dx = p_entry[0] - p_exit[0]
        dy = p_entry[1] - p_exit[1]
        dist = math.hypot(dx, dy)
        
        prev_exit_type = prev_glyph.get('exit_type', 'baseline')
        curr_entry_type = curr_glyph.get('entry_type', 'baseline_up')
        
        # High exit to baseline entry causes unnatural plunge across counter -> Pen Lift
        if prev_exit_type == 'high_waistline' and curr_entry_type == 'baseline_up':
            return False, "High exit to baseline entry incompatible -> Pen Lift"
            
        if dx < -0.01:
            return False, "Backward flow -> Pen Lift"
            
        if dist > 8.0 * scale:
            return False, "Excessive connector length -> Pen Lift"
            
        return True, "Valid natural cursive join"

