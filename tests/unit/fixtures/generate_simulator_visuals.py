import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "backend"))
sys.path.insert(0, str(root_dir / "tests" / "unit"))

import fitz
from app.services.pipeline_manager import PipelineManager
from app.gcode_generator.gcode_service import GCodeService
from app.simulator.toolpath_simulator import ToolpathSimulator
from app.models.schemas import (
    FullPipelineRequest, DocumentInput, RenderingOptions, MachineSettings,
    RenderedStrokes, BoundingBox, PageLayoutConfig
)
from fixtures.test_phase2b_complete import render_cursive_word

def generate_sim_visual():
    pm = PipelineManager()
    gcode_svc = GCodeService()
    sim_svc = ToolpathSimulator()
    machine = MachineSettings()
    scale = 0.225
    
    # Compare 'minimum' (high contrast in stroke count) and 'hello'
    test_words = ['hello', 'minimum']
    
    svg_w = 280.0
    svg_h = 160.0
    
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}mm" height="{svg_h}mm">',
        '<style>',
        '  .hdr { font-family: "Segoe UI", sans-serif; font-size: 6px; font-weight: bold; fill: #1a202c; }',
        '  .subhdr { font-family: "Segoe UI", sans-serif; font-size: 3.5px; fill: #718096; }',
        '  .lbl { font-family: "Segoe UI", sans-serif; font-size: 4px; font-weight: bold; fill: #2d3748; }',
        '  .stat { font-family: "Segoe UI", sans-serif; font-size: 3px; fill: #4a5568; }',
        '  .rapid { fill: none; stroke: #e53e3e; stroke-width: 0.2; stroke-dasharray: 1.5,1.5; opacity: 0.7; }',
        '  .draw { fill: none; stroke: #2b6cb0; stroke-width: 0.45; stroke-linecap: round; stroke-linejoin: round; }',
        '  .plunge { fill: #38a169; stroke: none; }',
        '  .retract { fill: #e53e3e; stroke: none; }',
        '  .frame { fill: #ffffff; stroke: #e2e8f0; stroke-width: 0.5; rx: 2; }',
        '</style>',
        f'<rect width="{svg_w}" height="{svg_h}" fill="#f8fafc"/>',
        '<text x="12" y="12" class="hdr">Phase 2B Kinematic Simulator Toolpath Comparison</text>',
        '<text x="12" y="17" class="subhdr">Rapid XY Trajectories (Red Dashed) vs G1 Drawing Motion (Blue Solid) vs Z Plunge/Retract (Green/Red Dots)</text>'
    ]
    
    cols = [
        ('Simplex (Sheared Sans)', 12.0, 'hershey_simplex'),
        ('Cursive (Contextual Ligatures)', 146.0, 'cursive')
    ]
    
    y_top = 28.0
    
    for word_idx, word in enumerate(test_words):
        y_panel = y_top + word_idx * 62.0
        
        # Simplex Simulation
        req = FullPipelineRequest(
            document=DocumentInput(text=word, file_type='raw_text'),
            rendering=RenderingOptions(),
            machine=machine
        )
        req.rendering.style.font_size_mm = 4.5
        req.rendering.style.font_family = 'hershey_simplex'
        req.rendering.humanize.enabled = False
        resp_simp = pm.run_full_pipeline(req)
        sim_simp = resp_simp.simulation
        
        # Panel Simplex
        svg_parts.append(f'<rect x="12" y="{y_panel}" width="122" height="56" class="frame"/>')
        svg_parts.append(f'<text x="16" y="{y_panel + 6}" class="lbl">{word} — Simplex</text>')
        svg_parts.append(f'<text x="16" y="{y_panel + 11}" class="stat">Strokes: {resp_simp.rendered.stroke_count} | Lifts: {resp_simp.gcode.validation.pen_lift_count} | Time: {sim_simp.total_time_seconds:.2f}s | Rapid: {sim_simp.total_rapid_distance_mm:.1f}mm | Z: {sim_simp.total_z_distance_mm:.1f}mm</text>')
        
        # Draw Simplex toolpath segments
        x_off_simp = 16.0 - resp_simp.rendered.bounds.x_min + 5.0
        y_off_simp = y_panel + 38.0 - resp_simp.rendered.bounds.y_max + 10.0
        
        for seg in sim_simp.segments:
            p1 = (seg.start_point[0] + x_off_simp, seg.start_point[1] + y_off_simp)
            p2 = (seg.end_point[0] + x_off_simp, seg.end_point[1] + y_off_simp)
            if seg.type == "RAPID":
                svg_parts.append(f'<line x1="{p1[0]:.2f}" y1="{p1[1]:.2f}" x2="{p2[0]:.2f}" y2="{p2[1]:.2f}" class="rapid"/>')
            elif seg.type == "DRAW":
                svg_parts.append(f'<line x1="{p1[0]:.2f}" y1="{p1[1]:.2f}" x2="{p2[0]:.2f}" y2="{p2[1]:.2f}" class="draw"/>')
            elif seg.type == "PEN_DOWN":
                svg_parts.append(f'<circle cx="{p2[0]:.2f}" cy="{p2[1]:.2f}" r="0.45" class="plunge"/>')
            elif seg.type == "PEN_UP":
                svg_parts.append(f'<circle cx="{p1[0]:.2f}" cy="{p1[1]:.2f}" r="0.45" class="retract"/>')
                
        # Cursive Simulation
        cur_strokes, _, conn_log = render_cursive_word(word=word, scale=scale, x_start=15.0, y_base=30.0)
        all_pts = [p for s in cur_strokes for p in s]
        x_coords = [p[0] for p in all_pts]
        y_coords = [p[1] for p in all_pts]
        bounds = BoundingBox(x_min=min(x_coords), y_min=min(y_coords), x_max=max(x_coords), y_max=max(y_coords))
        rs_cur = RenderedStrokes(
            strokes=cur_strokes,
            bounds=bounds,
            stroke_count=len(cur_strokes),
            point_count=len(all_pts),
            layout=PageLayoutConfig()
        )
        gcode_cur = gcode_svc.validate_and_generate(rs_cur, machine)
        sim_cur = sim_svc.simulate(
            gcode_cur.gcode,
            default_pen_up_z=machine.pen_up_z,
            rapid_feed_z=machine.feed_rate_z_rapid,
            rapid_feed_xy=machine.feed_rate_travel
        )
        
        # Panel Cursive
        svg_parts.append(f'<rect x="146" y="{y_panel}" width="122" height="56" class="frame"/>')
        svg_parts.append(f'<text x="150" y="{y_panel + 6}" class="lbl">{word} — Genuine Cursive</text>')
        svg_parts.append(f'<text x="150" y="{y_panel + 11}" class="stat">Strokes: {rs_cur.stroke_count} | Lifts: {gcode_cur.validation.pen_lift_count} | Time: {sim_cur.total_time_seconds:.2f}s | Rapid: {sim_cur.total_rapid_distance_mm:.1f}mm | Z: {sim_cur.total_z_distance_mm:.1f}mm</text>')
        
        x_off_cur = 150.0 - bounds.x_min + 5.0
        y_off_cur = y_panel + 38.0 - bounds.y_max + 10.0
        
        for seg in sim_cur.segments:
            p1 = (seg.start_point[0] + x_off_cur, seg.start_point[1] + y_off_cur)
            p2 = (seg.end_point[0] + x_off_cur, seg.end_point[1] + y_off_cur)
            if seg.type == "RAPID":
                svg_parts.append(f'<line x1="{p1[0]:.2f}" y1="{p1[1]:.2f}" x2="{p2[0]:.2f}" y2="{p2[1]:.2f}" class="rapid"/>')
            elif seg.type == "DRAW":
                svg_parts.append(f'<line x1="{p1[0]:.2f}" y1="{p1[1]:.2f}" x2="{p2[0]:.2f}" y2="{p2[1]:.2f}" class="draw"/>')
            elif seg.type == "PEN_DOWN":
                svg_parts.append(f'<circle cx="{p2[0]:.2f}" cy="{p2[1]:.2f}" r="0.45" class="plunge"/>')
            elif seg.type == "PEN_UP":
                svg_parts.append(f'<circle cx="{p1[0]:.2f}" cy="{p1[1]:.2f}" r="0.45" class="retract"/>')
                
    svg_parts.append('</svg>')
    
    sim_svg_path = Path("backend/tests/fixtures/simulator_toolpath_comparison.svg")
    sim_svg_path.write_text("\n".join(svg_parts), encoding="utf-8")
    
    doc = fitz.open(stream="\n".join(svg_parts).encode('utf-8'), filetype='svg')
    pix = doc[0].get_pixmap(dpi=200)
    sim_png_path = Path("backend/tests/fixtures/simulator_toolpath_comparison.png")
    pix.save(str(sim_png_path))
    print(f"Saved simulator visualization to: {sim_svg_path} and {sim_png_path}")

if __name__ == '__main__':
    generate_sim_visual()

