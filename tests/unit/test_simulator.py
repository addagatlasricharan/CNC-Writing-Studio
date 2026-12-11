import pytest
from app.simulator.toolpath_simulator import ToolpathSimulator

def test_simulator_toolpath_parsing():
    sim = ToolpathSimulator()

    gcode = """
    G21 ; mm
    G90 ; absolute
    G0 Z5.0
    G0 X10.0 Y10.0 F3000
    G1 Z0.0 F600
    G1 X30.0 Y10.0 F1500
    G0 Z5.0
    G0 X0.0 Y0.0
    M2
    """

    res = sim.simulate(gcode)

    assert res.is_valid is True
    assert len(res.segments) > 0
    assert res.total_draw_distance_mm == 20.0
    assert res.total_rapid_distance_mm > 0.0
    assert res.total_time_seconds > 0.0
    assert res.bounds.x_max == 30.0
    assert res.bounds.y_max == 10.0


def test_simulator_dwell_timing():
    sim = ToolpathSimulator()

    base_gcode = """
    G21
    G90
    G0 X0 Y0 F3000
    G1 X10 Y0 F600
    M2
    """
    res_base = sim.simulate(base_gcode)

    # Add single G4 P0.05 (50ms dwell in seconds)
    gcode_with_dwell = """
    G21
    G90
    G4 P0.05
    G0 X0 Y0 F3000
    G1 X10 Y0 F600
    M2
    """
    res_dwell = sim.simulate(gcode_with_dwell)

    # Difference must be exactly 0.05s
    time_diff = res_dwell.total_time_seconds - res_base.total_time_seconds
    assert abs(time_diff - 0.05) < 0.001

    # Add 7 dwells of 0.05s each (total 0.35s)
    gcode_multi_dwell = """
    G21
    G90
    G4 P0.05
    G0 X0 Y0 F3000
    G4 P0.05
    G1 X10 Y0 F600
    G4 P0.05
    G4 P0.05
    G4 P0.05
    G4 P0.05
    G4 P0.05
    M2
    """
    res_multi = sim.simulate(gcode_multi_dwell)
    multi_diff = res_multi.total_time_seconds - res_base.total_time_seconds
    assert abs(multi_diff - 0.35) < 0.001

    # Check G4 S (seconds) syntax compatibility
    gcode_s = """
    G21
    G90
    G4 S1.5
    M2
    """
    res_s = sim.simulate(gcode_s)
    assert abs(res_s.total_time_seconds - 1.5) < 0.001


def test_simulator_vertical_segment_classification():
    sim = ToolpathSimulator()

    gcode = """
    G21
    G90
    G0 X10.0 Y10.0 F3500
    G1 Z0.00 F600
    G1 X20.0 Y10.0 F1800
    G0 Z5.00
    M2
    """
    res = sim.simulate(gcode, default_pen_up_z=5.0, rapid_feed_z=600.0, rapid_feed_xy=3500.0)

    assert res.is_valid is True
    # Find segments
    pen_down = [s for s in res.segments if s.type == "PEN_DOWN"]
    pen_up = [s for s in res.segments if s.type == "PEN_UP"]
    draw = [s for s in res.segments if s.type == "DRAW"]
    rapid = [s for s in res.segments if s.type == "RAPID"]

    assert len(pen_down) == 1
    assert pen_down[0].feed_rate == 600.0
    assert pen_down[0].start_point[2] == 5.0
    assert pen_down[0].end_point[2] == 0.0

    assert len(pen_up) == 1
    # G0 Z5.00 must use configured rapid_feed_z (600.0), NOT inherited F1800
    assert pen_up[0].feed_rate == 600.0
    assert pen_up[0].start_point[2] == 0.0
    assert pen_up[0].end_point[2] == 5.0

    assert len(draw) == 1
    assert draw[0].feed_rate == 1800.0

    # Distances are separated
    assert res.total_z_distance_mm == 10.0  # 5 down + 5 up
    assert res.total_draw_distance_mm == 10.0  # X 10->20
    assert res.total_rapid_distance_mm > 0.0


def test_simulator_and_generator_reconciliation():
    from app.services.pipeline_manager import PipelineManager
    from app.models.schemas import FullPipelineRequest

    pm = PipelineManager()

    # 1. Z-axis mode with default parameters
    req_z = FullPipelineRequest(
        document={"text": "Hello CNC Plotter"},
        rendering={
            "style": {"font_family": "hershey_simplex", "font_size_mm": 5.0, "line_spacing_mm": 8.0},
            "humanize": {"enabled": False},
        },
        svg={},
        machine={
            "pen_mechanism": "z_axis",
            "pen_up_z": 5.0,
            "pen_down_z": 0.0,
            "feed_rate_z": 600.0,
            "feed_rate_z_rapid": 600.0,
            "pen_delay_ms": 50,
        },
    )
    res_z = pm.run_full_pipeline(req_z)

    gcode_val = res_z.gcode.validation
    sim_res = res_z.simulation

    # Verify runtime matches within 5% tolerance
    time_diff_z = abs(gcode_val.estimated_draw_time_seconds - sim_res.total_time_seconds)
    tolerance_z = 0.05 * sim_res.total_time_seconds
    assert time_diff_z <= tolerance_z, f"Z-axis time mismatch: Gen={gcode_val.estimated_draw_time_seconds}s, Sim={sim_res.total_time_seconds}s"

    # Verify distance metrics match
    assert abs(gcode_val.total_draw_distance_mm - sim_res.total_draw_distance_mm) < 0.2
    assert abs(gcode_val.total_rapid_distance_mm - sim_res.total_rapid_distance_mm) < 0.2
    assert abs(gcode_val.total_z_distance_mm - sim_res.total_z_distance_mm) < 0.2

    # 2. Servo PWM mode (no physical Z-axis movements)
    req_s = FullPipelineRequest(
        document={"text": "Hello CNC Plotter"},
        rendering={
            "style": {"font_family": "hershey_simplex", "font_size_mm": 5.0, "line_spacing_mm": 8.0},
            "humanize": {"enabled": False},
        },
        svg={},
        machine={
            "pen_mechanism": "servo_pwm",
            "pen_up_command": "M5",
            "pen_down_command": "M3 S1000",
            "pen_delay_ms": 50,
        },
    )
    res_s = pm.run_full_pipeline(req_s)

    gcode_val_s = res_s.gcode.validation
    sim_res_s = res_s.simulation

    time_diff_s = abs(gcode_val_s.estimated_draw_time_seconds - sim_res_s.total_time_seconds)
    tolerance_s = 0.05 * sim_res_s.total_time_seconds
    assert time_diff_s <= tolerance_s, f"Servo time mismatch: Gen={gcode_val_s.estimated_draw_time_seconds}s, Sim={sim_res_s.total_time_seconds}s"

    assert gcode_val_s.total_z_distance_mm == 0.0
    assert sim_res_s.total_z_distance_mm == 0.0
    assert abs(gcode_val_s.total_draw_distance_mm - sim_res_s.total_draw_distance_mm) < 0.2
    assert abs(gcode_val_s.total_rapid_distance_mm - sim_res_s.total_rapid_distance_mm) < 0.2
