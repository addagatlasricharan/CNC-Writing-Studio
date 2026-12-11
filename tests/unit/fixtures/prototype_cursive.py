import math
import fitz
from pathlib import Path

def generate_cursive_word(word, glyphs, scale=0.35):
    # scale = font_size 7mm / 20 = 0.35
    x_cursor = 15.0
    y_base = 32.0
    cap_height = 20.0

    main_stroke = []
    delayed_strokes = []

    prev_glyph = None
    prev_exit_x = None
    prev_exit_y = None

    for idx, ch in enumerate(word):
        g = glyphs.get(ch)
        if not g:
            continue

        glyph_x_offset = x_cursor
        body = g['strokes'][0]

        mm_body = []
        for gx, gy in body:
            px = glyph_x_offset + gx * scale
            py = y_base + (gy - cap_height) * scale
            mm_body.append((round(px, 3), round(py, 3)))

        if prev_glyph is not None:
            # Generate connecting ligature from previous exit to mm_body[0]
            p_start = (prev_exit_x, prev_exit_y)
            p_end = mm_body[0]
            dx = p_end[0] - p_start[0]
            cp1 = (p_start[0] + dx * 0.4, p_start[1] + 0.1 * scale)
            cp2 = (p_end[0] - dx * 0.4, p_end[1] + 0.5 * scale)

            ligature_pts = []
            for step in range(1, 5):
                t = step / 4.0
                u = 1 - t
                u3 = u ** 3
                t3 = t ** 3
                lx = u3 * p_start[0] + 3 * (u**2) * t * cp1[0] + 3 * u * (t**2) * cp2[0] + t3 * p_end[0]
                ly = u3 * p_start[1] + 3 * (u**2) * t * cp1[1] + 3 * u * (t**2) * cp2[1] + t3 * p_end[1]
                ligature_pts.append((round(lx, 3), round(ly, 3)))

            main_stroke.extend(ligature_pts)
            main_stroke.extend(mm_body[1:])
        else:
            main_stroke.extend(mm_body)

        prev_glyph = g
        prev_exit_x = mm_body[-1][0]
        prev_exit_y = mm_body[-1][1]

        if 'crossbars' in g:
            for bar in g['crossbars']:
                mm_bar = []
                for bx, by in bar:
                    px = glyph_x_offset + bx * scale
                    py = y_base + (by - cap_height) * scale
                    mm_bar.append((round(px, 3), round(py, 3)))
                delayed_strokes.append(mm_bar)

        x_cursor += g['width'] * scale

    all_strokes = [main_stroke] + delayed_strokes
    return all_strokes

glyphs = {
    'c': {
        'width': 9.0,
        'entry': (1.0, 11.0),
        'exit': (9.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [[(2.0, 13.0), (3.0, 10.5), (6.5, 10.5), (8.5, 12.0), (8.0, 13.5), (4.5, 12.5), (2.0, 14.5), (2.0, 17.5), (4.0, 20.0), (7.5, 20.0), (9.0, 18.0)]]
    },
    'a': {
        'width': 10.0,
        'entry': (0.5, 11.0),
        'exit': (10.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(7.5, 10.5), (5.0, 10.5), (2.5, 12.5), (1.5, 15.5), (2.5, 18.5), (5.0, 20.0), (7.5, 20.0), (8.5, 18.0), (8.5, 10.5), (8.5, 18.5), (9.0, 20.0), (10.0, 18.0)]
        ]
    },
    't': {
        'width': 8.0,
        'entry': (0.0, 12.0),
        'exit': (8.0, 18.0),
        'exit_type': 'baseline',
        'strokes': [
            [(3.5, 2.0), (3.5, 18.5), (5.0, 20.0), (8.0, 18.0)]
        ],
        'crossbars': [[(1.0, 8.0), (6.5, 8.0)]]
    }
}

strokes = generate_cursive_word('cat', glyphs, scale=0.35)
print('Generated strokes count for cat:', len(strokes))
print('Main continuous body stroke points:', len(strokes[0]))
print('Delayed crossbar stroke points:', len(strokes[1]))

out_dir = Path('backend/tests/fixtures')
svg_path = out_dir / 'prototype_cursive_cat.svg'
svg_lines = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="60mm" height="40mm" viewBox="0 0 60 40" style="background-color: #ffffff;">',
    '  <rect x="0" y="0" width="60" height="40" fill="#ffffff" stroke="#e2e8f0" stroke-width="0.3" />',
    '  <line x1="5" y1="32" x2="55" y2="32" stroke="#cbd5e1" stroke-width="0.2" stroke-dasharray="1,1" />',
    '  <g fill="none" stroke="#1e3a8a" stroke-width="0.35" stroke-linecap="round" stroke-linejoin="round">'
]
for s in strokes:
    pts_str = ' '.join(f'{p[0]},{p[1]}' for p in s)
    svg_lines.append(f'    <polyline points="{pts_str}" />')
svg_lines.append('  </g>')
svg_lines.append('</svg>')

with open(svg_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(svg_lines))

doc = fitz.open(str(svg_path))
pix = doc[0].get_pixmap(dpi=200)
png_path = out_dir / 'prototype_cursive_cat.png'
pix.save(str(png_path))
print(f'Successfully generated prototype SVG: {svg_path} and PNG: {png_path}')

