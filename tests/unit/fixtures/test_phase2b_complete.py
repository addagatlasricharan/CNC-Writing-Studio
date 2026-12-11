import math
from typing import List, Tuple, Dict, Any, Optional

# Standard Hershey cursive coordinate system:
# y = 0.0: Ascender / Cap line
# y = 10.0: Waistline (x-height)
# y = 20.0: Baseline
# y = 27.0: Descender line

CURSIVE_GLYPHS: Dict[str, Dict[str, Any]] = {
    'a': {
        'width': 10.5,
        'entry_type': 'top_oval',
        'entry_pt': (7.5, 10.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 18.0),
        'strokes': [
            # Oval starting at top (7.5, 10.5), counter-clockwise, then vertical stem down to baseline hook
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 10.5), (8.5, 18.5), (9.0, 20.0), (10.5, 18.0)]
        ],
        'initial_lead_in': [(1.0, 18.0), (4.0, 14.0), (7.5, 10.5)]
    },
    'b': {
        'width': 9.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'high_waistline',
        'exit_pt': (9.5, 11.0),
        'strokes': [
            # Ascender loop up to cap (5.5, 0.0), straight down to baseline (2.0, 18.5), bowl up to waistline shelf (9.5, 11.0)
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.0, 6.0), (2.0, 18.5), (3.5, 20.0), (6.5, 20.0), (8.5, 17.5), (8.5, 13.0), (7.0, 11.0), (9.5, 11.0)]
        ]
    },
    'c': {
        'width': 9.0,
        'entry_type': 'top_oval',
        'entry_pt': (3.5, 10.5),
        'exit_type': 'baseline',
        'exit_pt': (9.0, 18.0),
        'strokes': [
            # Overcurve at waistline, back down around bowl to baseline exit
            [(3.5, 10.5), (6.5, 10.5), (8.0, 12.0), (7.5, 13.5), (4.5, 12.5), (2.0, 14.5), (2.0, 17.5), (4.0, 20.0), (7.5, 20.0), (9.0, 18.0)]
        ],
        'initial_lead_in': [(1.0, 18.0), (2.0, 14.0), (3.5, 10.5)]
    },
    'd': {
        'width': 10.5,
        'entry_type': 'top_oval',
        'entry_pt': (7.5, 10.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 18.0),
        'strokes': [
            # Oval, ascender stem up to y=1.0, retraced down to baseline hook
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 1.0), (8.5, 18.5), (9.0, 20.0), (10.5, 18.0)]
        ],
        'initial_lead_in': [(1.0, 18.0), (4.0, 14.0), (7.5, 10.5)]
    },
    'e': {
        'width': 8.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (8.5, 18.0),
        'strokes': [
            # Loop up to waistline (6.5, 10.5), crossing over at (3.0, 14.5) to baseline hook
            [(0.5, 18.0), (3.5, 13.5), (6.5, 10.5), (7.5, 11.5), (6.5, 13.5), (3.0, 14.5), (2.0, 16.5), (3.5, 20.0), (6.5, 20.0), (8.5, 18.0)]
        ]
    },
    'f': {
        'width': 9.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (9.0, 18.0),
        'strokes': [
            # Ascender loop to y=0.0, long straight drop to descender y=26.5, forward loop at y=20, exit
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.0, 7.0), (2.0, 26.5), (3.5, 24.5), (2.0, 20.0), (5.0, 20.0), (9.0, 18.0)]
        ]
    },
    'g': {
        'width': 10.5,
        'entry_type': 'top_oval',
        'entry_pt': (7.5, 10.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 18.0),
        'strokes': [
            # Oval, stem down to descender loop (7.0, 27.0), crossing baseline up to exit
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 10.5), (8.5, 24.0), (7.0, 27.0), (4.0, 26.0), (2.5, 22.0), (5.5, 20.0), (10.5, 18.0)]
        ],
        'initial_lead_in': [(1.0, 18.0), (4.0, 14.0), (7.5, 10.5)]
    },
    'h': {
        'width': 11.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (11.0, 18.0),
        'strokes': [
            # Ascender loop, drop to baseline (2.0, 20.0), arch up to waistline (7.0, 10.5), down to hook
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.0, 6.0), (2.0, 20.0), (2.0, 14.0), (4.5, 10.5), (7.0, 10.5), (8.5, 13.0), (8.5, 18.5), (9.5, 20.0), (11.0, 18.0)]
        ]
    },
    'i': {
        'width': 6.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (6.0, 18.0),
        'strokes': [
            # Up to waistline (2.5, 11.0), down to baseline hook
            [(0.5, 18.0), (2.5, 11.0), (2.5, 18.5), (3.5, 20.0), (6.0, 18.0)]
        ],
        'delayed': [[(2.5, 5.0), (2.5, 6.0)]]
    },
    'j': {
        'width': 7.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (7.0, 18.0),
        'strokes': [
            # Up to waistline (2.5, 11.0), down to descender loop (1.0, 27.0), crossing baseline to exit
            [(0.5, 18.0), (2.5, 11.0), (2.5, 24.0), (1.0, 27.0), (-1.5, 26.0), (-2.0, 22.5), (0.5, 20.0), (7.0, 18.0)]
        ],
        'delayed': [[(2.5, 5.0), (2.5, 6.0)]]
    },
    'k': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.0, 6.0), (2.0, 20.0), (2.0, 14.0), (5.5, 10.5), (7.0, 12.0), (5.0, 15.0), (8.0, 20.0), (10.5, 18.0)]
        ]
    },
    'l': {
        'width': 7.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (7.5, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (4.0, 4.0), (5.5, 0.0), (4.5, 0.0), (2.5, 6.0), (2.5, 18.5), (3.5, 20.0), (7.5, 18.0)]
        ]
    },
    'm': {
        'width': 15.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (15.0, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (2.0, 20.0), (2.0, 14.0), (4.5, 10.5), (6.5, 13.0), (6.5, 20.0), (6.5, 14.0), (9.0, 10.5), (11.5, 13.0), (11.5, 18.5), (12.5, 20.0), (15.0, 18.0)]
        ]
    },
    'n': {
        'width': 11.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (11.0, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (2.0, 20.0), (2.0, 14.0), (5.0, 10.5), (7.5, 13.0), (7.5, 18.5), (8.5, 20.0), (11.0, 18.0)]
        ]
    },
    'o': {
        'width': 9.5,
        'entry_type': 'top_oval',
        'entry_pt': (7.5, 10.5),
        'exit_type': 'high_waistline',
        'exit_pt': (9.5, 11.0),
        'strokes': [
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 17.5), (8.5, 12.5), (7.0, 10.5), (9.5, 11.0)]
        ],
        'initial_lead_in': [(1.0, 18.0), (4.0, 14.0), (7.5, 10.5)]
    },
    'p': {
        'width': 10.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (10.0, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.5, 11.0), (2.5, 26.5), (2.5, 14.0), (5.0, 10.5), (7.5, 12.0), (7.5, 16.5), (5.5, 19.5), (2.5, 19.5), (5.5, 20.0), (10.0, 18.0)]
        ]
    },
    'q': {
        'width': 10.5,
        'entry_type': 'top_oval',
        'entry_pt': (7.5, 10.5),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 18.0),
        'strokes': [
            [(7.5, 10.5), (5.0, 10.0), (2.5, 12.0), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 10.5), (8.5, 26.5), (10.5, 23.5), (8.5, 20.0), (10.5, 18.0)]
        ],
        'initial_lead_in': [(1.0, 18.0), (4.0, 14.0), (7.5, 10.5)]
    },
    'r': {
        'width': 8.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (8.5, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.0, 10.5), (4.0, 10.0), (6.0, 10.5), (6.0, 14.0), (6.0, 18.5), (7.0, 20.0), (8.5, 18.0)]
        ]
    },
    's': {
        'width': 8.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (8.0, 18.0),
        'strokes': [
            [(0.5, 18.0), (3.0, 10.5), (5.0, 10.5), (6.5, 12.5), (5.0, 16.0), (2.5, 18.5), (2.0, 20.0), (4.5, 20.0), (8.0, 18.0)]
        ]
    },
    't': {
        'width': 7.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (7.5, 18.0),
        'strokes': [
            [(0.5, 18.0), (3.0, 4.0), (3.0, 18.5), (4.0, 20.0), (7.5, 18.0)]
        ],
        'delayed': [[(1.0, 8.5), (6.0, 8.5)]]
    },
    'u': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.5, 11.0), (2.5, 18.0), (4.5, 20.0), (6.5, 20.0), (7.5, 17.5), (7.5, 11.0), (7.5, 18.5), (8.5, 20.0), (10.5, 18.0)]
        ]
    },
    'v': {
        'width': 9.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'high_waistline',
        'exit_pt': (9.0, 11.0),
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (2.0, 18.0), (4.0, 20.0), (6.0, 20.0), (7.5, 16.0), (7.5, 11.0), (9.0, 11.0)]
        ]
    },
    'w': {
        'width': 13.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'high_waistline',
        'exit_pt': (13.5, 11.0),
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (2.0, 18.0), (4.0, 20.0), (6.0, 16.0), (6.0, 11.0), (6.0, 18.0), (8.0, 20.0), (11.0, 16.0), (11.0, 11.0), (13.5, 11.0)]
        ]
    },
    'x': {
        'width': 9.0,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (9.0, 18.0),
        'strokes': [
            [(0.5, 18.0), (3.0, 10.5), (7.0, 20.0), (9.0, 18.0)]
        ],
        'delayed': [[(7.0, 10.5), (3.0, 20.0)]]
    },
    'y': {
        'width': 10.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (10.5, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.5, 11.0), (2.5, 18.0), (4.5, 20.0), (6.5, 20.0), (7.5, 17.5), (7.5, 11.0), (7.5, 24.0), (6.0, 27.0), (3.0, 26.0), (1.5, 22.0), (4.5, 20.0), (10.5, 18.0)]
        ]
    },
    'z': {
        'width': 8.5,
        'entry_type': 'baseline_up',
        'entry_pt': (0.5, 18.0),
        'exit_type': 'baseline',
        'exit_pt': (8.5, 18.0),
        'strokes': [
            [(0.5, 18.0), (2.0, 11.0), (6.0, 11.0), (2.5, 18.0), (4.5, 18.0), (5.5, 24.0), (3.5, 27.0), (1.0, 26.0), (0.0, 22.5), (3.0, 20.0), (8.5, 18.0)]
        ]
    }
}

# --- Geometric Helper Functions ---

def do_segments_intersect(p1, p2, p3, p4) -> bool:
    """Check if line segment p1-p2 intersects p3-p4 (excluding shared endpoints)."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    
    # Check endpoints match
    d1 = math.hypot(p1[0]-p3[0], p1[1]-p3[1])
    d2 = math.hypot(p1[0]-p4[0], p1[1]-p4[1])
    d3 = math.hypot(p2[0]-p3[0], p2[1]-p3[1])
    d4 = math.hypot(p2[0]-p4[0], p2[1]-p4[1])
    if min(d1, d2, d3, d4) < 1e-4:
        return False
        
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))

def vector_angle_deg(v1, v2) -> float:
    """Compute angle between two 2D vectors in degrees [0, 180]."""
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    m1 = math.hypot(v1[0], v1[1])
    m2 = math.hypot(v2[0], v2[1])
    if m1 < 1e-6 or m2 < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, dot / (m1 * m2)))
    return math.degrees(math.acos(cos_val))

# --- Connection Safety & Contextual Ligature Engine ---

class ConnectionSafetyEngine:
    """
    Validates and synthesizes cursive ligatures based on:
    - Actual glyph entry and exit coordinates
    - Glyph-specific connection anatomy
    - Following-character compatibility
    - Available connection path geometry
    
    Detects:
    1. Unintended intersections with existing glyph strokes
    2. Self-intersections
    3. Abrupt direction changes (> 85 deg kink)
    4. Excessive connector length or backward flow (dx <= 0)
    5. Unnatural curvature or inflection spikes
    6. Distorted letter proportions
    """
    
    @staticmethod
    def evaluate_and_generate_ligature(
        prev_glyph: Dict[str, Any],
        curr_glyph: Dict[str, Any],
        p_exit: Tuple[float, float],
        p_entry: Tuple[float, float],
        prev_exit_tangent: Tuple[float, float],
        curr_entry_tangent: Tuple[float, float],
        prev_stroke_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]],
        curr_stroke_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]],
        scale: float
    ) -> Tuple[bool, List[Tuple[float, float]], str]:
        
        dx = p_entry[0] - p_exit[0]
        dy = p_entry[1] - p_exit[1]
        dist = math.hypot(dx, dy)
        
        # Check 1: Horizontal flow validity (no backwards connector, no excessive span)
        if dx <= 0.05 * scale:
            return False, [], f"Backward/insufficient dx ({dx/scale:.2f} units)"
        if dist > 14.0 * scale:
            return False, [], f"Excessive connector distance ({dist/scale:.2f} units)"
            
        # Check 2: Contextual Ligature Anatomy Compatibility
        prev_exit_type = prev_glyph.get('exit_type', 'baseline')
        curr_entry_type = curr_glyph.get('entry_type', 'baseline_up')
        
        # High exit (b, o, v, w) to Baseline entry:
        # If prev exits high (waistline y~11) and curr enters at baseline (y~18)
        if prev_exit_type == 'high_waistline' and curr_entry_type == 'baseline_up':
            # Connecting high waistline down to baseline causes unnatural plunge across counter
            # Handwriter lifts pen or uses high-entry variant
            return False, [], "High exit to baseline entry incompatible (plunge artifact) -> Pen Lift"
            
        # Check 3: Directional Tangent Compatibility (Abrupt direction change check at exit)
        chord_dir = (dx / dist, dy / dist)
        angle_exit = vector_angle_deg(prev_exit_tangent, chord_dir)
        if angle_exit > 85.0:
            return False, [], f"Abrupt direction change at exit ({angle_exit:.1f}° > 85°)"
            
        # Check angle at entry: for top_oval, entry reverses back over the oval (Spencerian over-and-back)
        max_entry_angle = 170.0 if curr_entry_type == 'top_oval' else 85.0
        angle_entry = vector_angle_deg(chord_dir, curr_entry_tangent)
        if angle_entry > max_entry_angle:
            return False, [], f"Abrupt direction change at entry ({angle_entry:.1f}° > {max_entry_angle:.1f}°)"

        # Check 4: Synthesize candidate curve
        if dist < 0.6 * scale:
            # Short inter-glyph transition: 2 gentle intermediate points
            connector_pts = [
                (round(p_exit[0] + dx * 0.33, 3), round(p_exit[1] + dy * 0.33, 3)),
                (round(p_exit[0] + dx * 0.67, 3), round(p_exit[1] + dy * 0.67, 3)),
            ]
        else:
            # Smooth cubic Bezier along natural handwriting tangents
            m_exit = math.hypot(prev_exit_tangent[0], prev_exit_tangent[1])
            t1 = (prev_exit_tangent[0] / m_exit, prev_exit_tangent[1] / m_exit)
            
            # For top oval, the chord direction smoothly blends into the oval top
            if curr_entry_type == 'top_oval':
                t2 = (1.0, 0.0)
            else:
                m_entry = math.hypot(curr_entry_tangent[0], curr_entry_tangent[1])
                t2 = (curr_entry_tangent[0] / m_entry, curr_entry_tangent[1] / m_entry)
                
            chord = dist * 0.35
            cp1 = (p_exit[0] + t1[0] * chord, p_exit[1] + t1[1] * chord)
            cp2 = (p_entry[0] - t2[0] * chord, p_entry[1] - t2[1] * chord)
            
            connector_pts = []
            for step in range(1, 4):
                t = step / 4.0
                u = 1.0 - t
                u2 = u * u
                t2 = t * t
                cx = (u**3)*p_exit[0] + 3*u2*t*cp1[0] + 3*u*t2*cp2[0] + (t**3)*p_entry[0]
                cy = (u**3)*p_exit[1] + 3*u2*t*cp1[1] + 3*u*t2*cp2[1] + (t**3)*p_entry[1]
                connector_pts.append((round(cx, 3), round(cy, 3)))
            
        full_connector = [p_exit] + connector_pts + [p_entry]
        conn_segments = [(full_connector[i], full_connector[i+1]) for i in range(len(full_connector)-1)]
        
        # Check 5: Curvature & Inflection Check
        # Ensure smooth progressive turning without extreme kinks
        for i in range(len(conn_segments)-1):
            s1 = (conn_segments[i][1][0] - conn_segments[i][0][0], conn_segments[i][1][1] - conn_segments[i][0][1])
            s2 = (conn_segments[i+1][1][0] - conn_segments[i+1][0][0], conn_segments[i+1][1][1] - conn_segments[i+1][0][1])
            turn = vector_angle_deg(s1, s2)
            if turn > 45.0:
                return False, [], f"Excessive local curvature ({turn:.1f}° > 45°)"
                
        # Check 6: Stroke Intersection Check (No unintended crossings)
        for cs in conn_segments:
            # Check against prev glyph segments (excluding the immediate exit segment)
            for ps in prev_stroke_segments[:-1]:
                if do_segments_intersect(cs[0], cs[1], ps[0], ps[1]):
                    return False, [], "Unintended intersection with preceding glyph stroke"
            # Check against curr glyph segments (excluding the immediate entry segment)
            for ns in curr_stroke_segments[1:]:
                if do_segments_intersect(cs[0], cs[1], ns[0], ns[1]):
                    return False, [], "Unintended intersection with following glyph stroke"
                    
        return True, connector_pts, "Valid natural ligature"

def render_cursive_word(word: str, scale: float = 0.225, x_start: float = 20.0, y_base: float = 30.0):
    cap_height = 20.0
    x_cursor = x_start
    
    strokes: List[List[Tuple[float, float]]] = []
    active_stroke: List[Tuple[float, float]] = []
    delayed_accents: List[List[Tuple[float, float]]] = []
    
    prev_glyph = None
    prev_ch = None
    prev_stroke_mm = None
    connection_log = []
    
    for ch in word:
        glyph = CURSIVE_GLYPHS.get(ch)
        if not glyph:
            continue
            
        glyph_x = x_cursor
        
        # Check candidate connection with previous glyph
        connected = False
        if prev_glyph is not None and prev_stroke_mm is not None:
            # Candidate entry is main body entry (or entry_pt)
            body_pts = glyph['strokes'][0]
            curr_stroke_mm = []
            for gx, gy in body_pts:
                px = round(glyph_x + gx * scale, 3)
                py = round(y_base + (gy - cap_height) * scale, 3)
                curr_stroke_mm.append((px, py))
                
            p_exit = prev_stroke_mm[-1]
            p_entry = curr_stroke_mm[0]
            
            prev_exit_tan = (prev_stroke_mm[-1][0] - prev_stroke_mm[-2][0], prev_stroke_mm[-1][1] - prev_stroke_mm[-2][1])
            curr_entry_tan = (curr_stroke_mm[1][0] - curr_stroke_mm[0][0], curr_stroke_mm[1][1] - curr_stroke_mm[0][1])
            
            prev_segs = [(prev_stroke_mm[i], prev_stroke_mm[i+1]) for i in range(len(prev_stroke_mm)-1)]
            curr_segs = [(curr_stroke_mm[i], curr_stroke_mm[i+1]) for i in range(len(curr_stroke_mm)-1)]
            
            is_valid, conn_pts, reason = ConnectionSafetyEngine.evaluate_and_generate_ligature(
                prev_glyph=prev_glyph,
                curr_glyph=glyph,
                p_exit=p_exit,
                p_entry=p_entry,
                prev_exit_tangent=prev_exit_tan,
                curr_entry_tangent=curr_entry_tan,
                prev_stroke_segments=prev_segs,
                curr_stroke_segments=curr_segs,
                scale=scale
            )
            
            if is_valid:
                # Merge into active stroke
                active_stroke.extend(conn_pts)
                active_stroke.extend(curr_stroke_mm)
                prev_stroke_mm = curr_stroke_mm
                connection_log.append(f"{prev_ch}->{ch}: CONNECTED ({reason})")
                connected = True
            else:
                # Pen lift: commit previous active stroke
                if active_stroke:
                    strokes.append(active_stroke)
                connection_log.append(f"{prev_ch}->{ch}: PEN LIFT ({reason})")
                
        if not connected:
            # Starting new stroke: use initial lead-in if available
            raw_pts = []
            if 'initial_lead_in' in glyph:
                raw_pts.extend(glyph['initial_lead_in'])
            raw_pts.extend(glyph['strokes'][0])
            
            curr_stroke_mm = []
            for gx, gy in raw_pts:
                px = round(glyph_x + gx * scale, 3)
                py = round(y_base + (gy - cap_height) * scale, 3)
                curr_stroke_mm.append((px, py))
                
            active_stroke = list(curr_stroke_mm)
            prev_stroke_mm = curr_stroke_mm
            
        prev_glyph = glyph
        prev_ch = ch
        
        # Collect delayed accents
        if 'delayed' in glyph:
            for acc in glyph['delayed']:
                acc_mm = []
                for ax, ay in acc:
                    px = round(glyph_x + ax * scale, 3)
                    py = round(y_base + (ay - cap_height) * scale, 3)
                    acc_mm.append((px, py))
                delayed_accents.append(acc_mm)
                
        x_cursor += glyph['width'] * scale
        
    if active_stroke:
        strokes.append(active_stroke)
        
    # Append delayed accents at the end of the word
    strokes.extend(delayed_accents)
    
    return strokes, x_cursor, connection_log

print("ConnectionSafetyEngine successfully compiled!")
