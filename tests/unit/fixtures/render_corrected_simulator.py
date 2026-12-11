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
from fixtures.test_refined_cursive import render_refined_word

def render_corrected_simulator():
    pm = PipelineManager()
    gcode_svc = GCodeService()
    sim_svc = ToolpathSimulator()
    machine = MachineSettings()
    scale = 0.225
    
    # Showcase two representative words: 'minimum' (high stroke reduction) and 'hello'
    test_words = ['hello', 'minimum']
    
    svg_w = 280.0
    svg_h = 165.0
    
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}mm" height="{svg_h}mm">',
        '<style>',
        '  .hdr { font-family: "Segoe UI", sans-serif; font-size: 5.5px; font-weight: bold; fill: #1a202c; }',
        '  .subhdr { font-family: "Segoe UI", sans-serif; font-size: 3.2px; fill: #718096; }',
        '  .lbl { font-family: "Segoe UI", sans-serif; font-size: 3.8px; font-weight: bold; fill: #2d3748; }',
        '  .stat { font-family: "Segoe UI", sans-serif; font-size: 2.8px; fill: #4a5568; }',
        '  .card { fill: #ffffff; stroke: #cbd5e0; stroke-width: 0.4; rx: 3; }',
        '  .canvas-box { fill: #fcfcfc; stroke: #edf2f7; stroke-width: 0.3; }',
        '  .rapid { fill: none; stroke: #e53e3e; stroke-width: 0.22; stroke-dasharray: 1.2,1.2; opacity: 0.75; }',
        '  .draw { fill: none; stroke: #2b6cb0; stroke-width: 0.45; stroke-linecap: round; stroke-linejoin: round; }',
        '  .plunge { fill: #38a169; stroke: none; }',
        '  .retract { fill: #e53e3e; stroke: none; }',
        '  .origin-mark { stroke: #4a5568; stroke-width: 0.2; fill: none; }',
        '  .origin-txt { font-family: "Segoe UI", sans-serif; font-size: 2.2px; fill: #4a5568; }',
        '  .legend { font-family: "Segoe UI", sans-serif; font-size: 2.5px; fill: #4a5568; }',
        '</style>',
        f'<rect width="{svg_w}" height="{svg_h}" fill="#f8fafc"/>',
        '<text x="12" y="11" class="hdr">Phase 2B Corrected Kinematic Simulator Toolpath Comparison</text>',
        '<text x="12" y="16" class="subhdr">Complete CNC machine space framed from Safe Park (0,0) to drawing envelope with zero clipped trajectories</text>',
        
        # Legend
        '<line x1="12" y1="21" x2="18" y2="21" class="rapid"/>',
        '<text x="20" y="22" class="legend">Rapid Air Travel (G0)</text>',
        '<line x1="55" y1="21" x2="62" y2="21" class="draw"/>',
        '<text x="64" y="22" class="legend">Drawing Path (G1)</text>',
        '<circle cx="95" cy="21" r="0.5" class="plunge"/>',
        '<text x="98" y="22" class="legend">Z Plunge</text>',
        '<circle cx="120" cy="21" r="0.5" class="retract"/>',
        '<text x="123" y="22" class="legend">Z Retract</text>',
    ]
    
    card_w = 124.0
    card_h = 62.0
    y_top = 28.0
    
    for word_idx, word in enumerate(test_words):
        y_panel = y_top + word_idx * 66.0
        
        # 1. Simplex Simulation
        req = FullPipelineRequest(
            document=DocumentInput(text=word, file_type='raw_text'),
            rendering=RenderingOptions(),
            machine=machine
        )
        req.rendering.style.font_size_mm = 4.5
        req.rendering.style.font_family = 'hershey_simplex'
        req.rendering.humanize.enabled = False
        resp_s = pm.run_full_pipeline(req)
        sim_s = resp_s.simulation
        val_s = resp_s.gcode.validation
        
        # 2. Cursive Simulation
        c_strokes, _, _ = render_refined_word(word, scale=scale, x_start=20.0, y_base=28.0)
        all_pts = [p for s in c_strokes for p in s]
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        bounds = BoundingBox(x_min=min(xs), y_min=min(ys), x_max=max(xs), y_max=max(ys))
        rs_c = RenderedStrokes(
            strokes=c_strokes,
            bounds=bounds,
            stroke_count=len(c_strokes),
            point_count=len(all_pts),
            layout=PageLayoutConfig()
        )
        gc_c = gcode_svc.validate_and_generate(rs_c, machine)
        sim_c = sim_svc.simulate(
            gc_c.gcode,
            default_pen_up_z=machine.pen_up_z,
            rapid_feed_z=machine.feed_rate_z_rapid,
            rapid_feed_xy=machine.feed_rate_travel
        )
        val_c = gc_c.validation
        
        # Draw Simplex Card
        card_x_s = 12.0
        svg_parts.extend([
            f'<rect x="{card_x_s}" y="{y_panel}" width="{card_w}" height="{card_h}" class="card"/>',
            f'<text x="{card_x_s + 4}" y="{y_panel + 6}" class="lbl">{word} — Simplex (Sheared Sans)</text>',
            f'<text x="{card_x_s + 4}" y="{y_panel + 10.5}" class="stat">Strokes: {resp_s.rendered.stroke_count} | Lifts: {val_s.pen_lift_count} | Time: {sim_s.total_time_seconds:.2f}s | Rapid XY: {val_s.total_rapid_distance_mm:.1f}mm | Z: {val_s.total_z_distance_mm:.1f}mm</text>'
        ])
        
        # Viewport framing for Simplex: include ALL points (including 0,0)
        all_x_s = [p[0] for seg in sim_s.segments for p in (seg.start_point, seg.end_point)]
        all_y_s = [p[1] for seg in sim_s.segments for p in (seg.start_point, seg.end_point)]
        min_x_s, max_x_s = min(all_x_s), max(all_x_s)
        min_y_s, max_y_s = min(all_y_s), max(all_y_s)
        bbox_w_s = max(1.0, max_x_s - min_x_s)
        bbox_h_s = max(1.0, max_y_s - min_y_s)
        
        canv_x_s = card_x_s + 4.0
        canv_y_s = y_panel + 13.0
        canv_w_s = card_w - 8.0
        canv_h_s = card_h - 16.0
        
        svg_parts.append(f'<rect x="{canv_x_s}" y="{canv_y_s}" width="{canv_w_s}" height="{canv_h_s}" class="canvas-box"/>')
        
        scale_s = min((canv_w_s - 4.0) / bbox_w_s, (canv_h_s - 4.0) / bbox_h_s)
        off_x_s = canv_x_s + 2.0 + (canv_w_s - 4.0 - bbox_w_s * scale_s) / 2.0 - min_x_s * scale_s
        off_y_s = canv_y_s + 2.0 + (canv_h_s - 4.0 - bbox_h_s * scale_s) / 2.0 - min_y_s * scale_s
        
        def map_pt_s(pt):
            return (round(off_x_s + pt[0] * scale_s, 2), round(off_y_s + pt[1] * scale_s, 2))
            
        # Draw Machine Origin (0,0)
        p_orig_s = map_pt_s((0.0, 0.0))
        svg_parts.extend([
            f'<circle cx="{p_orig_s[0]}" cy="{p_orig_s[1]}" r="1.0" class="origin-mark"/>',
            f'<line x1="{p_orig_s[0]-1.4}" y1="{p_orig_s[1]}" x2="{p_orig_s[0]+1.4}" y2="{p_orig_s[1]}" class="origin-mark"/>',
            f'<line x1="{p_orig_s[0]}" y1="{p_orig_s[1]-1.4}" x2="{p_orig_s[0]}" y2="{p_orig_s[1]+1.4}" class="origin-mark"/>',
            f'<text x="{p_orig_s[0]+2.0}" y="{p_orig_s[1]+1.0}" class="origin-txt">Park (0,0)</text>'
        ])
        
        for seg in sim_s.segments:
            p1 = map_pt_s(seg.start_point)
            p2 = map_pt_s(seg.end_point)
            if seg.type == "RAPID":
                svg_parts.append(f'<line x1="{p1[0]}" y1="{p1[1]}" x2="{p2[0]}" y2="{p2[1]}" class="rapid"/>')
            elif seg.type == "DRAW":
                svg_parts.append(f'<line x1="{p1[0]}" y1="{p1[1]}" x2="{p2[0]}" y2="{p2[1]}" class="draw"/>')
            elif seg.type == "PEN_DOWN":
                svg_parts.append(f'<circle cx="{p2[0]}" cy="{p2[1]}" r="0.45" class="plunge"/>')
            elif seg.type == "PEN_UP":
                svg_parts.append(f'<circle cx="{p1[0]}" cy="{p1[1]}" r="0.45" class="retract"/>')
                
        # Draw Cursive Card
        card_x_c = 144.0
        svg_parts.extend([
            f'<rect x="{card_x_c}" y="{y_panel}" width="{card_w}" height="{card_h}" class="card"/>',
            f'<text x="{card_x_c + 4}" y="{y_panel + 6}" class="lbl">{word} — Refined Cursive (Genuine Script)</text>',
            f'<text x="{card_x_c + 4}" y="{y_panel + 10.5}" class="stat">Strokes: {rs_c.stroke_count} | Lifts: {val_c.pen_lift_count} | Time: {sim_c.total_time_seconds:.2f}s | Rapid XY: {val_c.total_rapid_distance_mm:.1f}mm | Z: {val_c.total_z_distance_mm:.1f}mm</text>'
        ])
        
        # Viewport framing for Cursive
        all_x_c = [p[0] for seg in sim_c.segments for p in (seg.start_point, seg.end_point)]
        all_y_c = [p[1] for seg in sim_c.segments for p in (seg.start_point, seg.end_point)]
        min_x_c, max_x_c = min(all_x_c), max(all_x_c)
        min_y_c, max_y_c = min(all_y_c), max(all_y_c)
        bbox_w_c = max(1.0, max_x_c - min_x_c)
        bbox_h_c = max(1.0, max_y_c - min_y_c)
        
        canv_x_c = card_x_c + 4.0
        canv_y_c = y_panel + 13.0
        canv_w_c = card_w - 8.0
        canv_h_c = card_h - 16.0
        
        svg_parts.append(f'<rect x="{canv_x_c}" y="{canv_y_c}" width="{canv_w_c}" height="{canv_h_c}" class="canvas-box"/>')
        
        scale_c = min((canv_w_c - 4.0) / bbox_w_c, (canv_h_c - 4.0) / bbox_h_c)
        off_x_c = canv_x_c + 2.0 + (canv_w_c - 4.0 - bbox_w_c * scale_c) / 2.0 - min_x_c * scale_c
        off_y_c = canv_y_c + 2.0 + (canv_h_c - 4.0 - bbox_h_c * scale_c) / 2.0 - min_y_c * scale_c
        
        def map_pt_c(pt):
            return (round(off_x_c + pt[0] * scale_c, 2), round(off_y_c + pt[1] * scale_c, 2))
            
        p_orig_c = map_pt_c((0.0, 0.0))
        svg_parts.extend([
            f'<circle cx="{p_orig_c[0]}" cy="{p_orig_c[1]}" r="1.0" class="origin-mark"/>',
            f'<line x1="{p_orig_c[0]-1.4}" y1="{p_orig_c[1]}" x2="{p_orig_c[0]+1.4}" y2="{p_orig_c[1]}" class="origin-mark"/>',
            f'<line x1="{p_orig_c[0]}" y1="{p_orig_c[1]-1.4}" x2="{p_orig_c[0]}" y2="{p_orig_c[1]+1.4}" class="origin-mark"/>',
            f'<text x="{p_orig_c[0]+2.0}" y="{p_orig_c[1]+1.0}" class="origin-txt">Park (0,0)</text>'
        ])
        
        for seg in sim_c.segments:
            p1 = map_pt_c(seg.start_point)
            p2 = map_pt_c(seg.end_point)
            if seg.type == "RAPID":
                svg_parts.append(f'<line x1="{p1[0]}" y1="{p1[1]}" x2="{p2[0]}" y2="{p2[1]}" class="rapid"/>')
            elif seg.type == "DRAW":
                svg_parts.append(f'<line x1="{p1[0]}" y1="{p1[1]}" x2="{p2[0]}" y2="{p2[1]}" class="draw"/>')
            elif seg.type == "PEN_DOWN":
                svg_parts.append(f'<circle cx="{p2[0]}" cy="{p2[1]}" r="0.45" class="plunge"/>')
            elif seg.type == "PEN_UP":
                svg_parts.append(f'<circle cx="{p1[0]}" cy="{p1[1]}" r="0.45" class="retract"/>')
                
    svg_parts.append('</svg>')
    
    sim_svg_path = Path("backend/tests/fixtures/refined_simulator_toolpath_comparison.svg")
    sim_svg_path.write_text("\n".join(svg_parts), encoding="utf-8")
    
    doc = fitz.open(stream="\n".join(svg_parts).encode('utf-8'), filetype='svg')
    pix = doc[0].get_pixmap(dpi=200)
    sim_png_path = Path("backend/tests/fixtures/refined_simulator_toolpath_comparison.png")
    pix.save(str(sim_png_path))
    print(f"Saved Corrected Simulator Preview to: {sim_svg_path} and {sim_png_path}")

if __name__ == '__main__':
    render_corrected_simulator()

