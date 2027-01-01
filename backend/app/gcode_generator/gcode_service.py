import math
from typing import List, Tuple, Dict, Any, Optional, Set
from app.models.schemas import (
    RenderedStrokes,
    MachineSettings,
    GCodeValidationResult,
    GCodeOutput,
    BoundingBox,
)

class GCodeService:
    """
    Transforms vector strokes into optimized, safety-validated CNC G-code.
    Performs boundary checks, feed rate bounding, 2-Opt TSP travel optimization,
    strict tolerance G2/G3 biarc fitting with G1 fallback,
    and supports both Z-axis stepper and RC Servo pen mechanisms.
    """

    def __init__(self):
        pass

    def _distance(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def optimize_stroke_order(
        self, strokes: List[List[Tuple[float, float]]], start_pos: Tuple[float, float] = (0.0, 0.0)
    ) -> List[List[Tuple[float, float]]]:
        """
        Two-stage toolpath optimization:
        1. Spatial grid / Nearest Neighbor with reversible stroke direction.
        2. Single-stroke flip refinement and 2-Opt edge swap heuristics to minimize G0 rapid air travel.
        """
        if not strokes or len(strokes) <= 1:
            return [list(s) for s in strokes]

        n = len(strokes)
        tour: List[List[Tuple[float, float]]] = []

        if n <= 120:
            remaining = [list(s) for s in strokes if len(s) > 0]
            current_pos = start_pos

            # Stage 1: Greedy Nearest Neighbor with reversible stroke evaluation
            while remaining:
                best_idx = 0
                best_dist = float("inf")
                best_reversed = False

                for i, stroke in enumerate(remaining):
                    dist_normal = self._distance(current_pos, stroke[0])
                    dist_reversed = self._distance(current_pos, stroke[-1])

                    if dist_normal < best_dist:
                        best_dist = dist_normal
                        best_idx = i
                        best_reversed = False

                    if dist_reversed < best_dist:
                        best_dist = dist_reversed
                        best_idx = i
                        best_reversed = True

                chosen = remaining.pop(best_idx)
                if best_reversed:
                    chosen.reverse()

                tour.append(chosen)
                current_pos = chosen[-1]
        else:
            # Accelerated 2D spatial grid indexing for high performance on large documents (N > 120)
            valid_strokes = [list(s) for s in strokes if len(s) > 0]
            m = len(valid_strokes)
            min_x = min(min(s[0][0], s[-1][0]) for s in valid_strokes)
            max_x = max(max(s[0][0], s[-1][0]) for s in valid_strokes)
            min_y = min(min(s[0][1], s[-1][1]) for s in valid_strokes)
            max_y = max(max(s[0][1], s[-1][1]) for s in valid_strokes)

            area = max(1.0, (max_x - min_x) * (max_y - min_y))
            cell_size = max(5.0, math.sqrt(area / (m / 8.0)))
            inv_cell = 1.0 / cell_size

            grid: Dict[Tuple[int, int], Set[int]] = {}
            for idx, s in enumerate(valid_strokes):
                c1 = (int(s[0][0] * inv_cell), int(s[0][1] * inv_cell))
                c2 = (int(s[-1][0] * inv_cell), int(s[-1][1] * inv_cell))
                grid.setdefault(c1, set()).add(idx)
                grid.setdefault(c2, set()).add(idx)

            active = set(range(m))
            current_pos = start_pos

            while active:
                cx = int(current_pos[0] * inv_cell)
                cy = int(current_pos[1] * inv_cell)

                best_idx = -1
                best_d2 = float("inf")
                best_rev = False

                max_ring = 3
                ring = 0
                found_candidates = False

                while ring <= max_ring:
                    candidates: Set[int] = set()
                    if ring == 0:
                        if (cx, cy) in grid:
                            candidates.update(grid[(cx, cy)] & active)
                    else:
                        for dx in range(-ring, ring + 1):
                            for dy in (-ring, ring):
                                cell = (cx + dx, cy + dy)
                                if cell in grid:
                                    candidates.update(grid[cell] & active)
                        for dy in range(-ring + 1, ring):
                            for dx in (-ring, ring):
                                cell = (cx + dx, cy + dy)
                                if cell in grid:
                                    candidates.update(grid[cell] & active)

                    if candidates:
                        for idx in candidates:
                            s = valid_strokes[idx]
                            d_norm = (current_pos[0] - s[0][0])**2 + (current_pos[1] - s[0][1])**2
                            d_rev = (current_pos[0] - s[-1][0])**2 + (current_pos[1] - s[-1][1])**2
                            if d_norm < best_d2:
                                best_d2 = d_norm
                                best_idx = idx
                                best_rev = False
                            if d_rev < best_d2:
                                best_d2 = d_rev
                                best_idx = idx
                                best_rev = True
                        found_candidates = True
                        break
                    ring += 1

                if not found_candidates or best_idx == -1:
                    for idx in active:
                        s = valid_strokes[idx]
                        d_norm = (current_pos[0] - s[0][0])**2 + (current_pos[1] - s[0][1])**2
                        d_rev = (current_pos[0] - s[-1][0])**2 + (current_pos[1] - s[-1][1])**2
                        if d_norm < best_d2:
                            best_d2 = d_norm
                            best_idx = idx
                            best_rev = False
                        if d_rev < best_d2:
                            best_d2 = d_rev
                            best_idx = idx
                            best_rev = True

                active.remove(best_idx)
                chosen = list(valid_strokes[best_idx])
                if best_rev:
                    chosen.reverse()
                tour.append(chosen)
                current_pos = chosen[-1]

        # Stage 2: Single-stroke flip refinement
        n = len(tour)
        for _ in range(2):
            for i in range(n):
                prev_end = start_pos if i == 0 else tour[i - 1][-1]
                next_start = start_pos if i == n - 1 else tour[i + 1][0]
                cur_start, cur_end = tour[i][0], tour[i][-1]

                cost_as_is = self._distance(prev_end, cur_start) + self._distance(cur_end, next_start)
                cost_flipped = self._distance(prev_end, cur_end) + self._distance(cur_start, next_start)

                if cost_flipped < cost_as_is - 1e-4:
                    tour[i].reverse()

        # Stage 3: 2-Opt edge swap with subsequence reversal
        max_passes = 2 if n > 200 else 4
        window_size = 30 if n > 200 else 40
        for _ in range(max_passes):
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, min(n, i + window_size)):
                    prev_end = start_pos if i == 0 else tour[i - 1][-1]
                    next_start = start_pos if j == n - 1 else tour[j + 1][0]

                    d_old = self._distance(prev_end, tour[i][0]) + self._distance(tour[j][-1], next_start)
                    d_new = self._distance(prev_end, tour[j][-1]) + self._distance(tour[i][0], next_start)

                    if d_new < d_old - 1e-4:
                        sub = tour[i : j + 1]
                        sub.reverse()
                        for s in sub:
                            s.reverse()
                        tour[i : j + 1] = sub
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break

        return tour

    def _fit_circular_arc(
        self, pts: List[Tuple[float, float]], tolerance_mm: float = 0.002
    ) -> Optional[Tuple[float, float, float, float, str]]:
        """
        Fits a circular arc through >= 4 pts.
        Returns (I, J, end_x, end_y, cmd) if valid and strictly within tolerance_mm
        (including post-.3f rounding check to prevent Grbl Error 33 and <= 180 deg sweep),
        or None to trigger automatic G1 linear fallback.
        """
        # Require at least 4 points so a circle fit is overdetermined; 3-point sharp
        # corners otherwise always yield zero residual and balloon into huge loops.
        if len(pts) < 4:
            return None

        p_start = pts[0]
        p_mid = pts[len(pts) // 2]
        p_end = pts[-1]

        x1, y1 = p_start
        x2, y2 = p_mid
        x3, y3 = p_end

        if math.hypot(x3 - x1, y3 - y1) < 0.01:
            return None

        d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(d) < 1e-6:
            return None  # Collinear points -> Fallback to G1

        sq1 = x1 * x1 + y1 * y1
        sq2 = x2 * x2 + y2 * y2
        sq3 = x3 * x3 + y3 * y3

        cx = (sq1 * (y2 - y3) + sq2 * (y3 - y1) + sq3 * (y1 - y2)) / d
        cy = (sq1 * (x3 - x2) + sq2 * (x1 - x3) + sq3 * (x2 - x1)) / d

        I = cx - x1
        J = cy - y1
        r_start = math.hypot(I, J)
        r_end = math.hypot(x3 - cx, y3 - cy)

        # Bound radius to avoid zero-radius errors or near-collinear numerical blowup
        if r_start < 0.05 or r_start > 2000.0:
            return None

        # 1. Strict endpoint radius tolerance check (Grbl Error 33 prevention)
        if abs(r_start - r_end) > tolerance_mm:
            return None

        # 2. Intermediate points radial tolerance check
        for p in pts[1:-1]:
            r_mid = math.hypot(p[0] - cx, p[1] - cy)
            if abs(r_mid - r_start) > tolerance_mm:
                return None

        # 3. Direction determination & monotonic <= 180 deg sweep validation
        cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
        if abs(cross) < 1e-8:
            return None
        cmd = "G2" if cross < 0 else "G3"

        a_start = math.atan2(-J, -I)
        a_end = math.atan2(y3 - cy, x3 - cx)
        total_sweep = ((a_start - a_end) if cmd == "G2" else (a_end - a_start)) % (2.0 * math.pi)
        if total_sweep < 1e-4 or total_sweep > math.pi + 1e-3:
            return None

        prev_sw = 0.0
        for p in pts[1:-1]:
            a_p = math.atan2(p[1] - cy, p[0] - cx)
            sw_p = ((a_start - a_p) if cmd == "G2" else (a_p - a_start)) % (2.0 * math.pi)
            if sw_p > total_sweep + 0.01 or sw_p < prev_sw - 0.005:
                return None
            prev_sw = sw_p

        # 4. Post-formatting (.3f) Grbl Error 33 radius consistency check
        I_r = round(I, 3)
        J_r = round(J, 3)
        x1_r, y1_r = round(x1, 3), round(y1, 3)
        x3_r, y3_r = round(x3, 3), round(y3, 3)
        r1_post = math.hypot(I_r, J_r)
        r2_post = math.hypot(x3_r - (x1_r + I_r), y3_r - (y1_r + J_r))
        if r1_post < 0.05 or abs(r1_post - r2_post) > tolerance_mm:
            return None

        return (I_r, J_r, x3_r, y3_r, cmd)

    def _generate_stroke_motions_with_arcs(
        self, stroke: List[Tuple[float, float]], machine: MachineSettings
    ) -> Tuple[List[str], float]:
        """
        Converts stroke polylines into G2/G3 biarcs when curvature conforms to
        strict circular tolerance <= arc_tolerance_mm, with automatic G1 linear fallback.
        Returns (gcode_lines, total_motion_distance_mm).
        """
        lines: List[str] = []
        total_dist = 0.0
        i = 0
        n = len(stroke)
        tol = getattr(machine, "arc_tolerance_mm", 0.002)

        while i < n - 1:
            if n - i < 4:
                next_pt = stroke[i + 1]
                total_dist += self._distance(stroke[i], next_pt)
                lines.append(
                    f"G1 X{next_pt[0]:.3f} Y{next_pt[1]:.3f} F{machine.feed_rate_draw:.0f}"
                )
                i += 1
                continue

            # Fast collinear check: if 3 consecutive points are nearly collinear, skip arc fitting
            p0, p1, p2 = stroke[i], stroke[i + 1], stroke[i + 2]
            dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
            dx2, dy2 = p2[0] - p0[0], p2[1] - p0[1]
            cross = abs(dx1 * dy2 - dy1 * dx2)
            chord_len = math.hypot(dx2, dy2)

            if chord_len < 1e-4 or cross < chord_len * tol:
                total_dist += self._distance(p0, p1)
                lines.append(
                    f"G1 X{p1[0]:.3f} Y{p1[1]:.3f} F{machine.feed_rate_draw:.0f}"
                )
                i += 1
                continue

            best_arc = None
            best_j = i + 1
            max_lookahead = min(n - 1, i + 12)

            # Monotonic arc expansion over >= 4 points
            for j in range(i + 3, max_lookahead + 1):
                arc_fit = self._fit_circular_arc(stroke[i : j + 1], tolerance_mm=tol)
                if arc_fit is not None:
                    best_arc = arc_fit
                    best_j = j
                else:
                    break

            if best_arc is not None:
                I, J, end_x, end_y, cmd = best_arc
                r_arc = math.hypot(I, J)
                cx_a, cy_a = stroke[i][0] + I, stroke[i][1] + J
                a1 = math.atan2(-J, -I)
                a2 = math.atan2(end_y - cy_a, end_x - cx_a)
                sweep = ((a1 - a2) if cmd == "G2" else (a2 - a1)) % (2.0 * math.pi)
                total_dist += r_arc * sweep
                lines.append(
                    f"{cmd} X{end_x:.3f} Y{end_y:.3f} I{I:.3f} J{J:.3f} F{machine.feed_rate_draw:.0f}"
                )
                i = best_j
            else:
                # Automatic G1 linear fallback
                next_pt = stroke[i + 1]
                total_dist += self._distance(stroke[i], next_pt)
                lines.append(
                    f"G1 X{next_pt[0]:.3f} Y{next_pt[1]:.3f} F{machine.feed_rate_draw:.0f}"
                )
                i += 1

        return lines, total_dist

    def validate_and_generate(
        self, strokes_data: RenderedStrokes, machine: MachineSettings, filename: str = "handwriting.gcode"
    ) -> GCodeOutput:
        errors: List[str] = []
        warnings: List[str] = []

        raw_strokes = [s for s in strokes_data.strokes if s]
        if not raw_strokes:
            errors.append("Cannot generate G-code: No strokes provided in input.")

        # Validate safe park coordinates against machine bed limits
        if machine.safe_park_x < 0.0 or machine.safe_park_x > machine.work_area_x_max:
            errors.append(
                f"safe_park_x ({machine.safe_park_x:.2f}mm) exceeds physical work area [0.0, {machine.work_area_x_max:.2f}mm]."
            )
        if machine.safe_park_y < 0.0 or machine.safe_park_y > machine.work_area_y_max:
            errors.append(
                f"safe_park_y ({machine.safe_park_y:.2f}mm) exceeds physical work area [0.0, {machine.work_area_y_max:.2f}mm]."
            )

        # Validate single-line servo/spindle commands to prevent G-code injection
        if machine.pen_mechanism != "z_axis":
            import re as _re
            safe_pen_cmd_re = _re.compile(r"^(?:M\d{1,3}|S\d+(?:\.\d+)?)(?:\s+[SP]\d+(?:\.\d+)?)*$", _re.IGNORECASE)
            for label, cmd in (("pen_up_command", machine.pen_up_command), ("pen_down_command", machine.pen_down_command)):
                cleaned = (cmd or "").strip()
                if not cleaned or any(ch in cleaned for ch in ("\n", "\r", ";", "(", ")")) or not safe_pen_cmd_re.fullmatch(cleaned):
                    errors.append(
                        f"Invalid {label}: must be a single safe M/S command (e.g. 'M5', 'M3 S1000')."
                    )

        # Determine Y-flip reference height when origin_corner == "bottom_left"
        flip_ref_y = machine.work_area_y_max
        if machine.origin_corner == "bottom_left" and raw_strokes:
            raw_max_y = max(pt[1] for s in raw_strokes for pt in s)
            page_h = getattr(strokes_data.layout, "page_height_mm", machine.work_area_y_max)
            bounded_page_h = min(machine.work_area_y_max, page_h)
            if raw_max_y <= bounded_page_h:
                flip_ref_y = bounded_page_h

        # 1. Stroke ordering optimization (map park position to input space if bottom_left)
        if machine.optimize_travel and raw_strokes:
            opt_start = (
                (machine.safe_park_x, flip_ref_y - machine.safe_park_y)
                if machine.origin_corner == "bottom_left"
                else (machine.safe_park_x, machine.safe_park_y)
            )
            optimized_strokes = self.optimize_stroke_order(raw_strokes, opt_start)
        else:
            optimized_strokes = raw_strokes

        # 2. Coordinate Transformation, Deduplication & Strict Boundary Validation
        transformed_strokes: List[List[Tuple[float, float]]] = []
        x_min = float("inf")
        y_min = float("inf")
        x_max = float("-inf")
        y_max = float("-inf")

        for stroke_idx, stroke in enumerate(optimized_strokes):
            transformed_stroke: List[Tuple[float, float]] = []
            for pt_idx, (x, y) in enumerate(stroke):
                # Coordinate mapping based on Origin Corner
                # Page coordinates: (0,0) is top-left, y grows downwards
                if machine.origin_corner == "bottom_left":
                    cnc_x = x
                    cnc_y = flip_ref_y - y
                else:
                    cnc_x = x
                    cnc_y = y

                if getattr(machine, "auto_clamp_bed", False):
                    cnc_x = max(0.0, min(machine.work_area_x_max, cnc_x))
                    cnc_y = max(0.0, min(machine.work_area_y_max, cnc_y))

                # Rigorous physical limit checking
                if cnc_x < 0.0 or cnc_x > machine.work_area_x_max:
                    errors.append(
                        f"Stroke {stroke_idx+1} pt {pt_idx+1}: X coordinate {cnc_x:.2f}mm "
                        f"exceeds physical work area [0.0, {machine.work_area_x_max:.2f}mm]."
                    )
                if cnc_y < 0.0 or cnc_y > machine.work_area_y_max:
                    errors.append(
                        f"Stroke {stroke_idx+1} pt {pt_idx+1}: Y coordinate {cnc_y:.2f}mm "
                        f"exceeds physical work area [0.0, {machine.work_area_y_max:.2f}mm]."
                    )

                pt_rounded = (round(cnc_x, 3), round(cnc_y, 3))
                if not transformed_stroke or transformed_stroke[-1] != pt_rounded:
                    transformed_stroke.append(pt_rounded)

                if cnc_x < x_min: x_min = cnc_x
                if cnc_x > x_max: x_max = cnc_x
                if cnc_y < y_min: y_min = cnc_y
                if cnc_y > y_max: y_max = cnc_y

            if transformed_stroke:
                transformed_strokes.append(transformed_stroke)

        if not transformed_strokes or x_min == float("inf"):
            x_min, y_min, x_max, y_max = 0.0, 0.0, 0.0, 0.0

        bounds = BoundingBox(
            x_min=round(x_min, 3),
            y_min=round(y_min, 3),
            x_max=round(x_max, 3),
            y_max=round(y_max, 3),
        )

        # Fail fast if validation errors exist (never synthesize unvalidated G-code)
        if errors:
            validation = GCodeValidationResult(
                is_valid=False,
                errors=errors,
                warnings=warnings,
                bounds=bounds,
                total_draw_distance_mm=0.0,
                total_rapid_distance_mm=0.0,
                total_z_distance_mm=0.0,
                estimated_draw_time_seconds=0.0,
                pen_lift_count=len(transformed_strokes),
            )
            return GCodeOutput(
                gcode="( G-CODE GENERATION ABORTED DUE TO VALIDATION ERRORS )\n"
                      + "\n".join(f"( - {err.replace('(', '[').replace(')', ']')} )" for err in errors),
                validation=validation,
                filename=filename,
            )

        def pen_up_block() -> List[str]:
            cmds = []
            if machine.pen_mechanism == "z_axis":
                cmds.append(f"G0 Z{machine.pen_up_z:.2f}")
            else:
                cmds.append(f"{machine.pen_up_command}")
            if machine.pen_delay_ms > 0:
                dwell_sec = machine.pen_delay_ms / 1000.0
                cmds.append(f"G4 P{dwell_sec:g}")
            return cmds

        def pen_down_block() -> List[str]:
            cmds = []
            if machine.pen_mechanism == "z_axis":
                cmds.append(f"G1 Z{machine.pen_down_z:.2f} F{machine.feed_rate_z:.0f}")
            else:
                cmds.append(f"{machine.pen_down_command}")
            if machine.pen_delay_ms > 0:
                dwell_sec = machine.pen_delay_ms / 1000.0
                cmds.append(f"G4 P{dwell_sec:g}")
            return cmds

        # 3. Synthesize Motion Body & Exact Kinematic Metrics
        body_lines: List[str] = []
        body_lines.extend(pen_up_block())
        body_lines.append(f"G0 X{machine.safe_park_x:.2f} Y{machine.safe_park_y:.2f} F{machine.feed_rate_travel:.0f}")

        total_draw_distance = 0.0
        total_rapid_distance = 0.0
        current_x, current_y = machine.safe_park_x, machine.safe_park_y
        pen_lift_count = len(transformed_strokes)

        for s_idx, stroke in enumerate(transformed_strokes):
            start_pt = stroke[0]
            total_rapid_distance += self._distance((current_x, current_y), start_pt)

            body_lines.append(f"( Stroke {s_idx+1} )")
            body_lines.append(f"G0 X{start_pt[0]:.3f} Y{start_pt[1]:.3f} F{machine.feed_rate_travel:.0f}")
            body_lines.extend(pen_down_block())

            if len(stroke) == 1:
                body_lines.append(f"G1 X{start_pt[0]:.3f} Y{start_pt[1]:.3f} F{machine.feed_rate_draw:.0f}")
            elif getattr(machine, "enable_arcs", False):
                arc_lines, arc_dist = self._generate_stroke_motions_with_arcs(stroke, machine)
                body_lines.extend(arc_lines)
                total_draw_distance += arc_dist
            else:
                for p_prev, pt in zip(stroke[:-1], stroke[1:]):
                    total_draw_distance += self._distance(p_prev, pt)
                    body_lines.append(f"G1 X{pt[0]:.3f} Y{pt[1]:.3f} F{machine.feed_rate_draw:.0f}")

            body_lines.extend(pen_up_block())
            current_x, current_y = stroke[-1]

        # Return to park
        total_rapid_distance += self._distance((current_x, current_y), (machine.safe_park_x, machine.safe_park_y))
        body_lines.append("( End Program )")
        body_lines.append(f"G0 X{machine.safe_park_x:.2f} Y{machine.safe_park_y:.2f} F{machine.feed_rate_travel:.0f}")
        body_lines.append("M2")

        # Time estimation (minutes converted to seconds)
        draw_time_sec = (total_draw_distance / machine.feed_rate_draw) * 60.0
        rapid_time_sec = (total_rapid_distance / machine.feed_rate_travel) * 60.0
        dwell_per_cmd_sec = (machine.pen_delay_ms / 1000.0) if machine.pen_delay_ms > 0 else 0.0
        total_dwell_count = (1 + 2 * pen_lift_count) if dwell_per_cmd_sec > 0 else 0
        dwell_time_sec = total_dwell_count * dwell_per_cmd_sec

        total_z_distance = 0.0
        z_motion_time_sec = 0.0
        if machine.pen_mechanism == "z_axis" and pen_lift_count > 0:
            z_travel_per_stroke = abs(machine.pen_up_z - machine.pen_down_z)
            total_z_distance = 2 * pen_lift_count * z_travel_per_stroke
            z_rapid_rate = getattr(machine, "feed_rate_z_rapid", machine.feed_rate_z) or machine.feed_rate_z
            z_down_time = pen_lift_count * (z_travel_per_stroke / machine.feed_rate_z) * 60.0
            z_up_time = pen_lift_count * (z_travel_per_stroke / z_rapid_rate) * 60.0
            z_motion_time_sec = z_down_time + z_up_time

        estimated_time_sec = draw_time_sec + rapid_time_sec + z_motion_time_sec + dwell_time_sec

        validation = GCodeValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            bounds=bounds,
            total_draw_distance_mm=round(total_draw_distance, 2),
            total_rapid_distance_mm=round(total_rapid_distance, 2),
            total_z_distance_mm=round(total_z_distance, 2),
            estimated_draw_time_seconds=round(estimated_time_sec, 1),
            pen_lift_count=pen_lift_count,
        )

        # 4. G-Code Header & Assembly (strict RS-274NGC / Grbl / FluidNC parenthesis comments)
        safe_profile = machine.profile_name.replace("(", "[").replace(")", "]")
        header_lines: List[str] = [
            "( CNC Handwriting Studio - Machine G-Code Program )",
            f"( Profile: {safe_profile} | Origin: {machine.origin_corner} )",
            f"( Pen Mechanism: {machine.pen_mechanism.upper()} | Total Strokes: {pen_lift_count} )",
            f"( Estimated Run Time: {estimated_time_sec:.1f}s | Draw: {total_draw_distance:.1f}mm | Rapid: {total_rapid_distance:.1f}mm )",
            "G21 ( Set units to millimeters )",
            "G90 ( Set absolute positioning )",
            "G94 ( Units per minute feed rate mode )",
            "G17 ( Select XY plane )",
        ]

        gcode_str = "\n".join(header_lines + body_lines) + "\n"

        return GCodeOutput(
            gcode=gcode_str,
            validation=validation,
            filename=filename,
        )
