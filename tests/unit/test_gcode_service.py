import pytest
from app.models.schemas import (
    RenderedStrokes,
    BoundingBox,
    PageLayoutConfig,
    MachineSettings,
)
from app.gcode_generator.gcode_service import GCodeService

def test_gcode_validation_boundary_rejection():
    service = GCodeService()

    # Stroke that deliberately exceeds work_area_x_max (300.0)
    out_of_bounds_strokes = [
        [(50.0, 50.0), (350.0, 50.0)]  # 350.0 > 300.0 limit
    ]

    strokes_data = RenderedStrokes(
        strokes=out_of_bounds_strokes,
        bounds=BoundingBox(x_min=50.0, y_min=50.0, x_max=350.0, y_max=50.0),
        stroke_count=1,
        point_count=2,
        layout=PageLayoutConfig(),
    )

    machine = MachineSettings(work_area_x_max=300.0, work_area_y_max=200.0)
    result = service.validate_and_generate(strokes_data, machine)

    # Mandatory Rule: Never generate machine-executable G-code from unvalidated input
    assert result.validation.is_valid is False
    assert len(result.validation.errors) > 0
    assert "exceeds physical work area" in result.validation.errors[0]
    assert "G-CODE GENERATION ABORTED" in result.gcode

def test_gcode_valid_generation():
    service = GCodeService()

    valid_strokes = [
        [(10.0, 10.0), (20.0, 10.0)],
        [(30.0, 30.0), (40.0, 30.0)],
    ]

    strokes_data = RenderedStrokes(
        strokes=valid_strokes,
        bounds=BoundingBox(x_min=10.0, y_min=10.0, x_max=40.0, y_max=30.0),
        stroke_count=2,
        point_count=4,
        layout=PageLayoutConfig(),
    )

    machine = MachineSettings(
        pen_mechanism="z_axis",
        pen_up_z=5.0,
        pen_down_z=0.0,
        feed_rate_draw=1500.0,
        feed_rate_travel=3000.0,
    )

    result = service.validate_and_generate(strokes_data, machine)

    assert result.validation.is_valid is True
    assert len(result.validation.errors) == 0
    assert "G21" in result.gcode
    assert "G90" in result.gcode
    assert "G0 Z5.00" in result.gcode
    assert "G1 Z0.00" in result.gcode
    assert result.validation.total_draw_distance_mm == 20.0
    assert result.validation.estimated_draw_time_seconds > 0.0

def test_gcode_servo_mechanism():
    service = GCodeService()

    valid_strokes = [[(15.0, 15.0), (25.0, 15.0)]]
    strokes_data = RenderedStrokes(
        strokes=valid_strokes,
        bounds=BoundingBox(x_min=15.0, y_min=15.0, x_max=25.0, y_max=15.0),
        stroke_count=1,
        point_count=2,
        layout=PageLayoutConfig(),
    )

    machine = MachineSettings(
        pen_mechanism="servo_pwm",
        pen_up_command="M5",
        pen_down_command="M3 S1000",
        pen_delay_ms=100,
    )

    result = service.validate_and_generate(strokes_data, machine)

    assert result.validation.is_valid is True
    assert "M3 S1000" in result.gcode
    assert "M5" in result.gcode
    assert "G4 P0.1" in result.gcode


def test_gcode_dwell_timing_conversion():
    service = GCodeService()

    valid_strokes = [[(15.0, 15.0), (25.0, 15.0)]]
    strokes_data = RenderedStrokes(
        strokes=valid_strokes,
        bounds=BoundingBox(x_min=15.0, y_min=15.0, x_max=25.0, y_max=15.0),
        stroke_count=1,
        point_count=2,
        layout=PageLayoutConfig(),
    )

    # 1. Test default 50ms dwell -> G4 P0.05
    machine_50ms = MachineSettings(pen_delay_ms=50)
    result_50ms = service.validate_and_generate(strokes_data, machine_50ms)
    assert result_50ms.validation.is_valid is True
    assert "G4 P0.05" in result_50ms.gcode
    assert "G4 P50" not in result_50ms.gcode

    # 2. Test 25ms dwell -> G4 P0.025
    machine_25ms = MachineSettings(pen_delay_ms=25)
    result_25ms = service.validate_and_generate(strokes_data, machine_25ms)
    assert result_25ms.validation.is_valid is True
    assert "G4 P0.025" in result_25ms.gcode
    assert "G4 P25" not in result_25ms.gcode


def test_gcode_dwell_zero_delay():
    service = GCodeService()

    valid_strokes = [[(15.0, 15.0), (25.0, 15.0)]]
    strokes_data = RenderedStrokes(
        strokes=valid_strokes,
        bounds=BoundingBox(x_min=15.0, y_min=15.0, x_max=25.0, y_max=15.0),
        stroke_count=1,
        point_count=2,
        layout=PageLayoutConfig(),
    )

    machine_0ms = MachineSettings(pen_delay_ms=0)
    result_0ms = service.validate_and_generate(strokes_data, machine_0ms)
    assert result_0ms.validation.is_valid is True
    assert "G4" not in result_0ms.gcode


def test_gcode_dwell_count_and_runtime_estimation():
    service = GCodeService()

    # Create N = 3 strokes
    strokes = [
        [(10.0, 10.0), (20.0, 10.0)],
        [(10.0, 15.0), (20.0, 15.0)],
        [(10.0, 20.0), (20.0, 20.0)],
    ]
    strokes_data = RenderedStrokes(
        strokes=strokes,
        bounds=BoundingBox(x_min=10.0, y_min=10.0, x_max=20.0, y_max=20.0),
        stroke_count=3,
        point_count=6,
        layout=PageLayoutConfig(),
    )

    machine = MachineSettings(pen_delay_ms=50)  # 50 ms = 0.05 s
    result = service.validate_and_generate(strokes_data, machine)

    assert result.validation.is_valid is True
    # For N=3 strokes, dwell count must be 1 initial pen-up + 2*N (pen-down + pen-up) = 1 + 6 = 7
    gcode_lines = result.gcode.splitlines()
    dwell_lines = [l for l in gcode_lines if l.strip() == "G4 P0.05"]
    assert len(dwell_lines) == 7

    # Verify that total estimated time includes dwell time:
    # draw_time = (30 mm / feed_rate_draw) * 60
    # rapid_time = (rapid_dist / feed_rate_travel) * 60
    # dwell_time = 7 * 0.05 = 0.35 s
    expected_dwell_sec = 7 * 0.05
    # Result with 0ms delay for baseline kinematic time
    machine_no_dwell = MachineSettings(pen_delay_ms=0)
    res_no_dwell = service.validate_and_generate(strokes_data, machine_no_dwell)
    time_diff = result.validation.estimated_draw_time_seconds - res_no_dwell.validation.estimated_draw_time_seconds
    assert abs(time_diff - expected_dwell_sec) < 0.15

    # Also test with N = 321 strokes (simulating large document like the 643 instances issue)
    # Fit within standard 300x200 work area
    large_strokes = [[(10.0 + float(i) * 0.5, 10.0), (10.0 + float(i) * 0.5 + 0.2, 10.0)] for i in range(321)]
    large_strokes_data = RenderedStrokes(
        strokes=large_strokes,
        bounds=BoundingBox(x_min=10.0, y_min=10.0, x_max=170.7, y_max=10.0),
        stroke_count=321,
        point_count=642,
        layout=PageLayoutConfig(),
    )
    large_res = service.validate_and_generate(large_strokes_data, machine)
    assert large_res.validation.is_valid is True
    large_dwells = [l for l in large_res.gcode.splitlines() if l.strip() == "G4 P0.05"]
    # 1 initial + 2 * 321 = 643 dwells
    assert len(large_dwells) == 643


def test_gcode_z_axis_timing_and_distance():
    service = GCodeService()

    # N = 2 strokes
    strokes = [
        [(15.0, 15.0), (25.0, 15.0)],
        [(15.0, 20.0), (25.0, 20.0)],
    ]
    strokes_data = RenderedStrokes(
        strokes=strokes,
        bounds=BoundingBox(x_min=15.0, y_min=15.0, x_max=25.0, y_max=20.0),
        stroke_count=2,
        point_count=4,
        layout=PageLayoutConfig(),
    )

    # 1. Standard Z-axis setup: 5mm plunge/retract @ 600 mm/min
    machine = MachineSettings(
        pen_mechanism="z_axis",
        pen_up_z=5.0,
        pen_down_z=0.0,
        feed_rate_z=600.0,
        feed_rate_z_rapid=600.0,
        pen_delay_ms=0,  # Isolate motion timing
    )
    result = service.validate_and_generate(strokes_data, machine)
    assert result.validation.is_valid is True

    # 2 strokes * (5mm down + 5mm up) = 20mm total Z distance
    assert result.validation.total_z_distance_mm == 20.0
    # Expected Z motion time: 2 * (5/600 * 60) + 2 * (5/600 * 60) = 1.0 + 1.0 = 2.0s
    expected_z_time = 2.0

    # Baseline with zero Z delta (e.g. pen_up_z == pen_down_z)
    machine_zero_z = MachineSettings(
        pen_mechanism="z_axis",
        pen_up_z=0.0,
        pen_down_z=0.0,
        feed_rate_z=600.0,
        feed_rate_z_rapid=600.0,
        pen_delay_ms=0,
    )
    res_zero = service.validate_and_generate(strokes_data, machine_zero_z)
    assert res_zero.validation.total_z_distance_mm == 0.0

    time_diff = result.validation.estimated_draw_time_seconds - res_zero.validation.estimated_draw_time_seconds
    assert abs(time_diff - expected_z_time) < 0.15

    # 2. Test faster rapid retract (e.g. 1200 mm/min)
    machine_fast_retract = MachineSettings(
        pen_mechanism="z_axis",
        pen_up_z=5.0,
        pen_down_z=0.0,
        feed_rate_z=600.0,
        feed_rate_z_rapid=1200.0,
        pen_delay_ms=0,
    )
    res_fast = service.validate_and_generate(strokes_data, machine_fast_retract)
    # Expected Z time: 2 * 0.5s down + 2 * 0.25s up = 1.5s
    time_diff_fast = res_fast.validation.estimated_draw_time_seconds - res_zero.validation.estimated_draw_time_seconds
    assert abs(time_diff_fast - 1.5) < 0.15


def test_gcode_servo_pwm_zero_z_distance():
    service = GCodeService()

    strokes = [[(15.0, 15.0), (25.0, 15.0)]]
    strokes_data = RenderedStrokes(
        strokes=strokes,
        bounds=BoundingBox(x_min=15.0, y_min=15.0, x_max=25.0, y_max=15.0),
        stroke_count=1,
        point_count=2,
        layout=PageLayoutConfig(),
    )

    machine = MachineSettings(
        pen_mechanism="servo_pwm",
        pen_up_command="M5",
        pen_down_command="M3 S1000",
        pen_delay_ms=50,
    )
    result = service.validate_and_generate(strokes_data, machine)
    assert result.validation.is_valid is True
    assert result.validation.total_z_distance_mm == 0.0


def test_gcode_arcs_reject_3point_sharp_corners_and_enforce_error33():
    """
    Sharp 3-point corners (e.g. letter V/N/W peaks) must NOT fit giant >180 deg G2/G3 arcs;
    must fall back cleanly to G1, and any emitted G2/G3 arc must satisfy Error 33 post-.3f.
    """
    import math, re
    service = GCodeService()

    # Sharp peak triangle (3 points) + true 6-point circular arc
    peak = [(51.2, 31.0), (52.94, 25.0), (54.8, 31.0)]
    true_arc = [(round(100.0 + 15.0 * math.cos(a), 3), round(100.0 + 15.0 * math.sin(a), 3))
                for a in [i * (math.pi / 12.0) for i in range(7)]]

    strokes_data = RenderedStrokes(
        strokes=[peak, true_arc],
        bounds=BoundingBox(x_min=51.2, y_min=25.0, x_max=115.0, y_max=115.0),
        stroke_count=2,
        point_count=len(peak) + len(true_arc),
        layout=PageLayoutConfig(page_width_mm=210.0, page_height_mm=220.0),
    )

    machine = MachineSettings(enable_arcs=True, arc_tolerance_mm=0.002, optimize_travel=False)
    res = service.validate_and_generate(strokes_data, machine)
    assert res.validation.is_valid is True

    # Stroke 1 (3-point sharp corner) must use G1 only, no G2/G3 loops
    s1_block = res.gcode.split("( Stroke 2 )")[0]
    assert "G2 " not in s1_block and "G3 " not in s1_block

    # Stroke 2 (7-point quarter circle) should emit G2/G3 and match Grbl Error 33 post-formatting
    cur_x, cur_y = 0.0, 0.0
    arc_count = 0
    for line in res.gcode.splitlines():
        m = re.match(r"^G([0123])\s+", line)
        if not m:
            continue
        g = int(m.group(1))
        mx = re.search(r"X([-\d.]+)", line)
        my = re.search(r"Y([-\d.]+)", line)
        mi = re.search(r"I([-\d.]+)", line)
        mj = re.search(r"J([-\d.]+)", line)
        nx = float(mx.group(1)) if mx else cur_x
        ny = float(my.group(1)) if my else cur_y
        if g in (2, 3) and mi and mj:
            arc_count += 1
            I, J = float(mi.group(1)), float(mj.group(1))
            r1 = math.hypot(I, J)
            r2 = math.hypot(nx - (cur_x + I), ny - (cur_y + J))
            assert abs(r1 - r2) <= 0.002
            cx, cy = cur_x + I, cur_y + J
            a1 = math.atan2(-J, -I)
            a2 = math.atan2(ny - cy, nx - cx)
            sweep = ((a1 - a2) if g == 2 else (a2 - a1)) % (2.0 * math.pi)
            assert sweep <= math.pi + 0.01
        cur_x, cur_y = nx, ny
    assert arc_count >= 1


def test_gcode_standard_rs274_comments_and_bottom_left_origin():
    """
    Validates RS-274NGC (...) comments (no bare ';' lines breaking Grbl) and
    accurate Y-flip coordinate mapping for bottom_left CNC origin.
    """
    service = GCodeService()
    strokes_data = RenderedStrokes(
        strokes=[[(10.0, 20.0), (50.0, 20.0)]],
        bounds=BoundingBox(x_min=10.0, y_min=20.0, x_max=50.0, y_max=20.0),
        stroke_count=1,
        point_count=2,
        layout=PageLayoutConfig(page_width_mm=210.0, page_height_mm=200.0),
    )
    machine = MachineSettings(work_area_x_max=300.0, work_area_y_max=220.0, origin_corner="bottom_left")
    res = service.validate_and_generate(strokes_data, machine)

    assert res.validation.is_valid is True
    assert ";" not in res.gcode
    assert "( CNC Handwriting Studio" in res.gcode
    # Page height 200mm <= bed 220mm -> y=20.0 flips to 200.0 - 20.0 = 180.0
    assert res.validation.bounds.y_min == 180.0
    assert "Y180.000" in res.gcode
