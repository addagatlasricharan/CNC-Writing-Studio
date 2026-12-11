import math
import random
from typing import List, Tuple
from app.models.schemas import (
    ExtractedContent,
    RenderingOptions,
    RenderedStrokes,
    BoundingBox,
)
from app.renderer.hershey_data import FONTS
from app.renderer.cursive_data import CURSIVE_LOWERCASE_GLYPHS

UNICODE_NORMALIZATION = {
    '“': '"',
    '”': '"',
    '‘': "'",
    '’': "'",
    '–': '-',
    '—': '-',
    '\u00a0': ' ',  # non-breaking space
}

class StrokeEngine:
    """
    Translates tokenized text lines into physical 2D single-stroke vector polylines,
    applying realistic humanization dynamics (baseline drift, variable slant, micro-spacing).
    """

    def __init__(self):
        pass

    def render(self, content: ExtractedContent, options: RenderingOptions) -> RenderedStrokes:
        if options.humanize.random_seed is not None:
            random.seed(options.humanize.random_seed)

        font_name = options.style.font_family
        font_dict = FONTS.get(font_name, FONTS["hershey_simplex"])

        # Base scale: glyph baseline is at y=20, cap at y=0, so cap height is 20 units
        cap_height_units = 20.0
        scale = options.style.font_size_mm / cap_height_units

        all_strokes: List[List[Tuple[float, float]]] = []
        total_points = 0

        # Boundary tracking
        x_min = float("inf")
        y_min = float("inf")
        x_max = float("-inf")
        y_max = float("-inf")

        for line in content.lines:
            x_cursor = line.x_start_mm
            y_base = line.y_position_mm

            # Line-level wave drift (simulates arm pivoting across the page)
            wave_phase = random.uniform(0, 2 * math.pi) if options.humanize.enabled else 0.0

            words = line.text.split(" ")
            for w_idx, word in enumerate(words):
                # Word-level slight slant variation
                if options.humanize.enabled:
                    word_slant = options.humanize.character_slant_deg + random.gauss(
                        0, options.humanize.slant_jitter_deg
                    )
                else:
                    word_slant = options.humanize.character_slant_deg

                slant_rad = math.radians(word_slant)
                tan_slant = math.tan(slant_rad)

                # Special branch: Genuine Cursive handwriting with connected ligatures
                if font_name == "hershey_script":
                    cursive_strokes, x_cursor = self._render_cursive_word(
                        word, x_cursor, y_base, scale, tan_slant, options, wave_phase
                    )
                    for c_stroke in cursive_strokes:
                        all_strokes.append(c_stroke)
                        total_points += len(c_stroke)
                        for pt_x_r, pt_y_r in c_stroke:
                            if pt_x_r < x_min: x_min = pt_x_r
                            if pt_x_r > x_max: x_max = pt_x_r
                            if pt_y_r < y_min: y_min = pt_y_r
                            if pt_y_r > y_max: y_max = pt_y_r
                else:
                    # Standard Hershey print rendering
                    for char in word:
                        norm_char = UNICODE_NORMALIZATION.get(char, char)
                        glyph = font_dict.get(norm_char)
                        if not glyph:
                            if norm_char.isspace() or not norm_char.isprintable():
                                x_cursor += (font_dict.get(" ", {}).get("width", 10) * scale) + options.style.letter_spacing_mm
                                continue
                            glyph = font_dict.get("?", font_dict.get(" ", {'width': 10, 'strokes': []}))

                        # Baseline jitter per character
                        if options.humanize.enabled:
                            char_wave = math.sin(x_cursor * 0.05 + wave_phase) * (options.humanize.baseline_jitter_mm * 0.4)
                            char_jitter = random.gauss(0, options.humanize.baseline_jitter_mm * 0.6)
                            char_y_offset = char_wave + char_jitter
                        else:
                            char_y_offset = 0.0

                        # Render character strokes
                        for stroke in glyph["strokes"]:
                            if not stroke:
                                continue
                            raw_stroke: List[Tuple[float, float]] = []
                            for gx, gy in stroke:
                                # gy: 0 (cap) to 20 (baseline), >20 (descenders)
                                # Convert to physical mm offset from baseline
                                dy_from_baseline_mm = (gy - cap_height_units) * scale
                                pt_y = y_base + dy_from_baseline_mm + char_y_offset

                                # Shear X based on vertical distance from baseline to produce slant
                                dx_shear_mm = -(dy_from_baseline_mm) * tan_slant
                                pt_x = x_cursor + (gx * scale) + dx_shear_mm

                                pt_x_r = round(pt_x, 3)
                                pt_y_r = round(pt_y, 3)

                                raw_stroke.append((pt_x_r, pt_y_r))

                            if raw_stroke:
                                current_stroke = self._smooth_stroke(raw_stroke, scale)
                                all_strokes.append(current_stroke)
                                total_points += len(current_stroke)
                                for pt_x_r, pt_y_r in current_stroke:
                                    if pt_x_r < x_min: x_min = pt_x_r
                                    if pt_x_r > x_max: x_max = pt_x_r
                                    if pt_y_r < y_min: y_min = pt_y_r
                                    if pt_y_r > y_max: y_max = pt_y_r

                        # Advance cursor for character
                        char_adv = (glyph["width"] * scale) + options.style.letter_spacing_mm
                        x_cursor += char_adv

                # Advance cursor for space between words
                if w_idx < len(words) - 1:
                    space_adv = options.style.word_spacing_mm
                    if options.humanize.enabled:
                        space_adv += random.gauss(0, options.humanize.spacing_jitter_mm)
                    x_cursor += max(1.0, space_adv)

        # Handle empty strokes edge case
        if not all_strokes:
            x_min = options.layout.margin_left_mm
            y_min = options.layout.margin_top_mm
            x_max = x_min
            y_max = y_min

        bounds = BoundingBox(
            x_min=round(x_min, 3),
            y_min=round(y_min, 3),
            x_max=round(x_max, 3),
            y_max=round(y_max, 3),
        )

        return RenderedStrokes(
            strokes=all_strokes,
            bounds=bounds,
            stroke_count=len(all_strokes),
            point_count=total_points,
            layout=options.layout,
        )

    def _render_cursive_word(
        self,
        word: str,
        x_cursor: float,
        y_base: float,
        scale: float,
        tan_slant: float,
        options: RenderingOptions,
        wave_phase: float,
    ) -> Tuple[List[List[Tuple[float, float]]], float]:
        """
        Renders a word using genuine connected cursive handwriting with Palmer/Spencerian ligatures.
        Connects consecutive lowercase letters, applies pen lifts at high-waistline exits,
        and renders delayed accents (crossbars and dots). Non-lowercase characters fall back cleanly.
        """
        cap_height_units = 20.0
        word_strokes: List[List[Tuple[float, float]]] = []
        active_stroke: List[Tuple[float, float]] = []
        delayed_accents: List[List[Tuple[float, float]]] = []
        prev_glyph = None
        cur_x = x_cursor

        for char in word:
            norm_char = UNICODE_NORMALIZATION.get(char, char)
            if norm_char in CURSIVE_LOWERCASE_GLYPHS:
                glyph = CURSIVE_LOWERCASE_GLYPHS[norm_char]

                # Baseline jitter per character
                if options.humanize.enabled:
                    char_wave = math.sin(cur_x * 0.05 + wave_phase) * (options.humanize.baseline_jitter_mm * 0.4)
                    char_jitter = random.gauss(0, options.humanize.baseline_jitter_mm * 0.6)
                    char_y_offset = char_wave + char_jitter
                else:
                    char_y_offset = 0.0

                body_pts = glyph['strokes'][0]
                pts_mm: List[Tuple[float, float]] = []
                for gx, gy in body_pts:
                    dy_from_baseline_mm = (gy - cap_height_units) * scale
                    pt_y = y_base + dy_from_baseline_mm + char_y_offset
                    dx_shear_mm = -(dy_from_baseline_mm) * tan_slant
                    pt_x = cur_x + (gx * scale) + dx_shear_mm
                    pts_mm.append((round(pt_x, 3), round(pt_y, 3)))

                # Connection rule evaluation
                can_connect = False
                if prev_glyph and active_stroke:
                    p_exit = active_stroke[-1]
                    p_entry = pts_mm[0]
                    dx = p_entry[0] - p_exit[0]
                    dy = p_entry[1] - p_exit[1]
                    prev_exit = prev_glyph.get('exit_type', 'baseline')
                    curr_entry = glyph.get('entry_type', 'baseline_up')
                    # Connect if baseline exit meets baseline_up entry without backward flow
                    if prev_exit == 'baseline' and curr_entry == 'baseline_up' and dx >= -0.01:
                        if math.hypot(dx, dy) <= 8.0 * scale:
                            can_connect = True

                if can_connect:
                    mid_pt = (
                        round(0.5 * (active_stroke[-1][0] + pts_mm[0][0]), 3),
                        round(0.5 * (active_stroke[-1][1] + pts_mm[0][1]), 3),
                    )
                    active_stroke.append(mid_pt)
                    active_stroke.extend(pts_mm[1:])
                else:
                    if active_stroke:
                        word_strokes.append(self._smooth_stroke(active_stroke, scale))
                    active_stroke = list(pts_mm)

                prev_glyph = glyph

                # Delayed accents (dots on i/j, crossbars on t/x)
                if 'delayed' in glyph:
                    for acc in glyph['delayed']:
                        acc_pts: List[Tuple[float, float]] = []
                        for ax, ay in acc:
                            dy = (ay - cap_height_units) * scale
                            ay_mm = y_base + dy + char_y_offset
                            ax_mm = cur_x + (ax * scale) - dy * tan_slant
                            acc_pts.append((round(ax_mm, 3), round(ay_mm, 3)))
                        delayed_accents.append(acc_pts)

                cur_x += (glyph['width'] * scale) + options.style.letter_spacing_mm
            else:
                # Fallback for uppercase, digits, punctuation within cursive mode
                if active_stroke:
                    word_strokes.append(self._smooth_stroke(active_stroke, scale))
                    active_stroke = []
                prev_glyph = None

                fallback_dict = FONTS.get("hershey_script", FONTS["hershey_simplex"])
                glyph = fallback_dict.get(norm_char)
                if not glyph:
                    if norm_char.isspace() or not norm_char.isprintable():
                        cur_x += (fallback_dict.get(" ", {}).get("width", 10) * scale) + options.style.letter_spacing_mm
                        continue
                    glyph = fallback_dict.get("?", fallback_dict.get(" ", {'width': 10, 'strokes': []}))

                if glyph.get("strokes"):
                    for st in glyph["strokes"]:
                        raw_st: List[Tuple[float, float]] = []
                        for gx, gy in st:
                            dy = (gy - cap_height_units) * scale
                            pt_y = y_base + dy
                            pt_x = cur_x + (gx * scale) - dy * tan_slant
                            raw_st.append((round(pt_x, 3), round(pt_y, 3)))
                        if raw_st:
                            word_strokes.append(self._smooth_stroke(raw_st, scale))
                cur_x += (glyph.get("width", 10) * scale) + options.style.letter_spacing_mm

        if active_stroke:
            word_strokes.append(self._smooth_stroke(active_stroke, scale))

        for acc in delayed_accents:
            if len(acc) >= 3:
                word_strokes.append(self._smooth_stroke(acc, scale))
            else:
                word_strokes.append(acc)

        return word_strokes, cur_x

    def _centripetal_catmull_rom(
        self,
        points: List[Tuple[float, float]],
        num_samples_per_seg: int = 4,
    ) -> List[Tuple[float, float]]:
        if len(points) < 3:
            return list(points)

        # Extrapolate ghost control points at endpoints for natural tangents
        p_start = (2 * points[0][0] - points[1][0], 2 * points[0][1] - points[1][1])
        p_end = (2 * points[-1][0] - points[-2][0], 2 * points[-1][1] - points[-2][1])
        pts = [p_start] + list(points) + [p_end]

        out: List[Tuple[float, float]] = [points[0]]
        for i in range(1, len(pts) - 2):
            p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]

            def get_t(t_prev: float, pa: Tuple[float, float], pb: Tuple[float, float], alpha: float = 0.5) -> float:
                d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                return t_prev + (d ** alpha if d > 0 else 0.0001)

            t0 = 0.0
            t1 = get_t(t0, p0, p1)
            t2 = get_t(t1, p1, p2)
            t3 = get_t(t2, p2, p3)

            for step in range(1, num_samples_per_seg + 1):
                t = t1 + (t2 - t1) * (step / num_samples_per_seg)

                a1_x = (t1 - t) / (t1 - t0) * p0[0] + (t - t0) / (t1 - t0) * p1[0]
                a1_y = (t1 - t) / (t1 - t0) * p0[1] + (t - t0) / (t1 - t0) * p1[1]
                a2_x = (t2 - t) / (t2 - t1) * p1[0] + (t - t1) / (t2 - t1) * p2[0]
                a2_y = (t2 - t) / (t2 - t1) * p1[1] + (t - t1) / (t2 - t1) * p2[1]
                a3_x = (t3 - t) / (t3 - t2) * p2[0] + (t - t2) / (t3 - t2) * p3[0]
                a3_y = (t3 - t) / (t3 - t2) * p2[1] + (t - t2) / (t3 - t2) * p3[1]

                b1_x = (t2 - t) / (t2 - t0) * a1_x + (t - t0) / (t2 - t0) * a2_x
                b1_y = (t2 - t) / (t2 - t0) * a1_y + (t - t0) / (t2 - t0) * a2_y
                b2_x = (t3 - t) / (t3 - t1) * a2_x + (t - t1) / (t3 - t1) * a3_x
                b2_y = (t3 - t) / (t3 - t1) * a2_y + (t - t1) / (t3 - t1) * a3_y

                c_x = (t2 - t) / (t2 - t1) * b1_x + (t - t1) / (t2 - t1) * b2_x
                c_y = (t2 - t) / (t2 - t1) * b1_y + (t - t1) / (t2 - t1) * b2_y

                out.append((round(c_x, 3), round(c_y, 3)))
        return out

    def _smooth_stroke(
        self,
        stroke: List[Tuple[float, float]],
        scale: float,
        corner_threshold_deg: float = 80.0,
    ) -> List[Tuple[float, float]]:
        if len(stroke) < 3:
            return stroke

        num_samples_per_seg = max(3, min(6, int(round(scale * 16))))

        # 1. Identify corner indices where deflection angle >= corner_threshold_deg
        corner_indices = [0]
        for i in range(1, len(stroke) - 1):
            p_prev, p_curr, p_next = stroke[i - 1], stroke[i], stroke[i + 1]
            v1 = (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
            v2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
            len1 = math.hypot(v1[0], v1[1])
            len2 = math.hypot(v2[0], v2[1])
            if len1 > 0 and len2 > 0:
                dot = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (len1 * len2)))
                turn_deg = math.degrees(math.acos(dot))
                if turn_deg >= corner_threshold_deg:
                    corner_indices.append(i)
        corner_indices.append(len(stroke) - 1)

        # 2. Interpolate each sub-segment between sharp corners
        smoothed_full: List[Tuple[float, float]] = []
        for s_idx in range(len(corner_indices) - 1):
            start_i = corner_indices[s_idx]
            end_i = corner_indices[s_idx + 1]
            sub = stroke[start_i : end_i + 1]
            if len(sub) == 2:
                # Straight line segment: preserve as exact straight segment
                sub_smoothed = sub
            else:
                # Curved segment: apply centripetal Catmull-Rom
                sub_smoothed = self._centripetal_catmull_rom(sub, num_samples_per_seg)

            if not smoothed_full:
                smoothed_full.extend(sub_smoothed)
            else:
                # Avoid duplicating the joint corner vertex
                smoothed_full.extend(sub_smoothed[1:])
        return smoothed_full
