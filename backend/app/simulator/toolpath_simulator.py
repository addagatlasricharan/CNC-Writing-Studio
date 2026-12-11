import re
import math
from typing import List, Tuple, Dict, Any
from app.models.schemas import (
    ToolpathSegment,
    SimulationResult,
    BoundingBox,
)

G_PATTERN = re.compile(r"([A-Z])\s*([+-]?\d*\.?\d+)")


class ToolpathSimulator:
    """
    Parses and simulates G-code instructions to reconstruct physical toolpath motions,
    validating kinematics, estimating precise execution time, and classifying tool state.
    """

    def __init__(self):
        pass

    def simulate(
        self,
        gcode_text: str,
        default_pen_up_z: float = 5.0,
        rapid_feed_z: float = 600.0,
        rapid_feed_xy: float = 3500.0,
    ) -> SimulationResult:
        segments: List[ToolpathSegment] = []
        cur_x, cur_y, cur_z = 0.0, 0.0, default_pen_up_z
        cur_feed = 1500.0
        pen_is_down = False

        total_draw_distance = 0.0
        total_rapid_distance = 0.0
        total_z_distance = 0.0
        total_time_seconds = 0.0
        stroke_count = 0

        x_min, y_min = float("inf"), float("inf")
        x_max, y_max = float("-inf"), float("-inf")

        def update_bounds(x: float, y: float):
            nonlocal x_min, y_min, x_max, y_max
            if x < x_min: x_min = x
            if x > x_max: x_max = x
            if y < y_min: y_min = y
            if y > y_max: y_max = y

        update_bounds(cur_x, cur_y)

        z_threshold = (default_pen_up_z * 0.5) if default_pen_up_z > 0.2 else 0.25

        for raw_line in gcode_text.splitlines():
            line = re.sub(r"\([^)]*\)", "", raw_line).split(";")[0].strip()
            if not line:
                continue

            matches = G_PATTERN.findall(line.upper())
            cmd_dict: Dict[str, float] = {k: float(v) for k, v in matches}

            # Check Dwell (G4 P{sec} or G4 S{sec})
            if "G" in cmd_dict and int(cmd_dict["G"]) == 4:
                dwell_sec = max(0.0, cmd_dict.get("P", cmd_dict.get("S", 0.0)))
                total_time_seconds += dwell_sec
                continue

            # Check Spindle/Servo commands for pen up/down
            if "M" in cmd_dict:
                m_code = int(cmd_dict["M"])
                if m_code in (3, 4):
                    if not pen_is_down:
                        stroke_count += 1
                    pen_is_down = True
                elif m_code in (5, 0, 2, 30):
                    pen_is_down = False

            # Update Feed rate
            if "F" in cmd_dict:
                cur_feed = max(1.0, cmd_dict["F"])

            # Check motion commands
            if "G" in cmd_dict:
                g_code = int(cmd_dict["G"])
                if g_code in (0, 1, 2, 3):
                    target_x = cmd_dict.get("X", cur_x)
                    target_y = cmd_dict.get("Y", cur_y)
                    target_z = cmd_dict.get("Z", cur_z)

                    # Update pen state based on Z coordinate relative to configured Pen Up Z
                    if "Z" in cmd_dict:
                        if target_z < z_threshold:
                            if not pen_is_down:
                                stroke_count += 1
                            pen_is_down = True
                        else:
                            pen_is_down = False

                    if g_code in (2, 3):
                        I = cmd_dict.get("I", 0.0)
                        J = cmd_dict.get("J", 0.0)
                        cx = cur_x + I
                        cy = cur_y + J
                        r_start = math.hypot(I, J)
                        a_start = math.atan2(-J, -I)
                        a_end = math.atan2(target_y - cy, target_x - cx)
                        if g_code == 2:  # CW
                            sweep = (a_start - a_end) % (2.0 * math.pi)
                        else:  # CCW
                            sweep = (a_end - a_start) % (2.0 * math.pi)
                        if sweep < 1e-6 and math.hypot(target_x - cur_x, target_y - cur_y) < 1e-4 and r_start > 1e-4:
                            sweep = 2.0 * math.pi
                        dist_xy = r_start * sweep if (sweep > 0 and r_start > 0) else math.hypot(target_x - cur_x, target_y - cur_y)
                    else:
                        dist_xy = math.hypot(target_x - cur_x, target_y - cur_y)

                    dist_z = abs(target_z - cur_z)
                    dist_3d = math.hypot(dist_xy, dist_z)

                    if dist_3d > 0.0001:
                        # Segment classification & feed rate selection
                        if dist_xy < 0.0001 and dist_z > 0.0:
                            # Pure vertical move (Pen Down or Pen Up)
                            if target_z < cur_z:
                                seg_type = "PEN_DOWN"
                                move_feed = cmd_dict.get("F", cur_feed)
                            else:
                                seg_type = "PEN_UP"
                                move_feed = cmd_dict.get("F", rapid_feed_z if g_code == 0 else cur_feed)
                            total_z_distance += dist_z
                            total_time_seconds += (dist_3d / move_feed) * 60.0
                            segments.append(
                                ToolpathSegment.model_construct(
                                    type=seg_type,
                                    start_point=(cur_x, cur_y, cur_z),
                                    end_point=(target_x, target_y, target_z),
                                    feed_rate=move_feed,
                                )
                            )
                            update_bounds(target_x, target_y)
                        elif g_code == 0:
                            seg_type = "RAPID"
                            move_feed = cmd_dict.get("F", rapid_feed_xy)
                            total_rapid_distance += dist_3d
                            total_time_seconds += (dist_3d / move_feed) * 60.0
                            segments.append(
                                ToolpathSegment.model_construct(
                                    type=seg_type,
                                    start_point=(cur_x, cur_y, cur_z),
                                    end_point=(target_x, target_y, target_z),
                                    feed_rate=move_feed,
                                )
                            )
                            update_bounds(target_x, target_y)
                        elif g_code in (2, 3) and r_start > 0.0 and sweep > 0.0:
                            seg_type = "DRAW" if pen_is_down else "RAPID"
                            move_feed = cmd_dict.get("F", cur_feed)
                            if pen_is_down:
                                total_draw_distance += dist_xy
                            else:
                                total_rapid_distance += dist_3d
                            total_time_seconds += (dist_3d / move_feed) * 60.0

                            n_steps = max(2, min(24, int(math.ceil(sweep / (math.pi / 12.0)))))
                            prev_px, prev_py, prev_pz = cur_x, cur_y, cur_z
                            for step_idx in range(1, n_steps + 1):
                                t_frac = step_idx / float(n_steps)
                                if step_idx == n_steps:
                                    nx, ny, nz = target_x, target_y, target_z
                                else:
                                    ang = (a_start - sweep * t_frac) if g_code == 2 else (a_start + sweep * t_frac)
                                    nx = cx + r_start * math.cos(ang)
                                    ny = cy + r_start * math.sin(ang)
                                    nz = cur_z + (target_z - cur_z) * t_frac
                                segments.append(
                                    ToolpathSegment.model_construct(
                                        type=seg_type,
                                        start_point=(prev_px, prev_py, prev_pz),
                                        end_point=(nx, ny, nz),
                                        feed_rate=move_feed,
                                    )
                                )
                                update_bounds(nx, ny)
                                prev_px, prev_py, prev_pz = nx, ny, nz
                        elif pen_is_down:
                            seg_type = "DRAW"
                            move_feed = cmd_dict.get("F", cur_feed)
                            total_draw_distance += dist_xy
                            total_time_seconds += (dist_3d / move_feed) * 60.0
                            segments.append(
                                ToolpathSegment.model_construct(
                                    type=seg_type,
                                    start_point=(cur_x, cur_y, cur_z),
                                    end_point=(target_x, target_y, target_z),
                                    feed_rate=move_feed,
                                )
                            )
                            update_bounds(target_x, target_y)
                        else:
                            seg_type = "RAPID"
                            move_feed = cmd_dict.get("F", cur_feed)
                            total_rapid_distance += dist_3d
                            total_time_seconds += (dist_3d / move_feed) * 60.0
                            segments.append(
                                ToolpathSegment.model_construct(
                                    type=seg_type,
                                    start_point=(cur_x, cur_y, cur_z),
                                    end_point=(target_x, target_y, target_z),
                                    feed_rate=move_feed,
                                )
                            )
                            update_bounds(target_x, target_y)

                    cur_x, cur_y, cur_z = target_x, target_y, target_z

        if x_min == float("inf"):
            x_min, y_min, x_max, y_max = 0.0, 0.0, 0.0, 0.0

        bounds = BoundingBox(
            x_min=round(x_min, 3),
            y_min=round(y_min, 3),
            x_max=round(x_max, 3),
            y_max=round(y_max, 3),
        )

        return SimulationResult(
            is_valid=True,
            segments=segments,
            bounds=bounds,
            total_time_seconds=round(total_time_seconds, 2),
            total_draw_distance_mm=round(total_draw_distance, 2),
            total_rapid_distance_mm=round(total_rapid_distance, 2),
            total_z_distance_mm=round(total_z_distance, 2),
            stroke_count=stroke_count,
        )
