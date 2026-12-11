import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "backend"))
sys.path.insert(0, str(root_dir / "tests" / "unit"))

import math
from typing import List, Tuple, Dict, Any
import fitz
from PIL import Image

from app.services.pipeline_manager import PipelineManager
from app.gcode_generator.gcode_service import GCodeService
from app.simulator.toolpath_simulator import ToolpathSimulator
from app.models.schemas import (
    FullPipelineRequest, DocumentInput, RenderingOptions, MachineSettings,
    RenderedStrokes, BoundingBox, PageLayoutConfig
)
from fixtures.test_refined_cursive import (
    REFINED_CURSIVE_GLYPHS, render_refined_word
)

def run_suite():
    words = ['cat', 'hello', 'minimum', 'beautiful', 'quick', 'jumping', 'programming']
    
    pm = PipelineManager()
    gcode_svc = GCodeService()
    sim_svc = ToolpathSimulator()
    machine = MachineSettings()
    scale = 0.225  # 4.5mm cap height / 20.0 cap height units
    
    benchmark_data = []
    simplex_render_data = []
    cursive_render_data = []
    
    y_start = 38.0
    row_pitch = 24.0
    
    for i, word in enumerate(words):
        y_row = y_start + i * row_pitch
        
        # 1. Simplex Pipeline (at standard x=20.0, y=28.0)
        req_simp = FullPipelineRequest(
            document=DocumentInput(text=word, file_type='raw_text'),
            rendering=RenderingOptions(),
            machine=machine
        )
        req_simp.rendering.style.font_size_mm = 4.5
        req_simp.rendering.style.font_family = 'hershey_simplex'
        req_simp.rendering.humanize.enabled = False
        
        resp_simp = pm.run_full_pipeline(req_simp)
        val_simp = resp_simp.gcode.validation
        sim_simp = resp_simp.simulation
        
        # Shift Simplex strokes to line up at row y_row in comparison preview
        # Original Simplex baseline is at y=28.0
        shifted_simp_strokes = []
        for s in resp_simp.rendered.strokes:
            shifted = [(round(p[0] - 5.0, 3), round(p[1] + (y_row - 28.0), 3)) for p in s]
            shifted_simp_strokes.append(shifted)
        simplex_render_data.append((word, shifted_simp_strokes, y_row))
        
        # 2. Cursive Pipeline (at exact same x=20.0, y=28.0 for benchmark fidelity)
        c_strokes_bm, _, conn_log = render_refined_word(
            word=word, scale=scale, x_start=20.0, y_base=28.0
        )
        all_pts_bm = [p for s in c_strokes_bm for p in s]
        xs_bm = [p[0] for p in all_pts_bm]
        ys_bm = [p[1] for p in all_pts_bm]
        bounds_bm = BoundingBox(
            x_min=min(xs_bm), y_min=min(ys_bm), x_max=max(xs_bm), y_max=max(ys_bm)
        )
        rs_cur = RenderedStrokes(
            strokes=c_strokes_bm,
            bounds=bounds_bm,
            stroke_count=len(c_strokes_bm),
            point_count=len(all_pts_bm),
            layout=PageLayoutConfig()
        )
        gcode_cur = gcode_svc.validate_and_generate(rs_cur, machine)
        sim_cur = sim_svc.simulate(
            gcode_cur.gcode,
            default_pen_up_z=machine.pen_up_z,
            rapid_feed_z=machine.feed_rate_z_rapid,
            rapid_feed_xy=machine.feed_rate_travel
        )
        val_cur = gcode_cur.validation
        
        # Shift Cursive strokes to line up at row y_row on the right column
        shifted_cur_strokes = []
        for s in c_strokes_bm:
            shifted = [(round(p[0] + 130.0, 3), round(p[1] + (y_row - 28.0), 3)) for p in s]
            shifted_cur_strokes.append(shifted)
        cursive_render_data.append((word, shifted_cur_strokes, y_row, conn_log))
        
        # Metric changes
        time_impr = (sim_simp.total_time_seconds - sim_cur.total_time_seconds) / sim_simp.total_time_seconds * 100.0
        stroke_impr = (resp_simp.rendered.stroke_count - rs_cur.stroke_count) / resp_simp.rendered.stroke_count * 100.0
        lift_impr = (val_simp.pen_lift_count - val_cur.pen_lift_count) / val_simp.pen_lift_count * 100.0
        rapid_impr = (val_simp.total_rapid_distance_mm - val_cur.total_rapid_distance_mm) / val_simp.total_rapid_distance_mm * 100.0
        z_impr = (val_simp.total_z_distance_mm - val_cur.total_z_distance_mm) / val_simp.total_z_distance_mm * 100.0
        draw_chg = (val_cur.total_draw_distance_mm - val_simp.total_draw_distance_mm) / val_simp.total_draw_distance_mm * 100.0
        
        benchmark_data.append({
            'word': word,
            'simplex': {
                'strokes': resp_simp.rendered.stroke_count,
                'lifts': val_simp.pen_lift_count,
                'draw_mm': round(val_simp.total_draw_distance_mm, 2),
                'rapid_mm': round(val_simp.total_rapid_distance_mm, 2),
                'z_mm': round(val_simp.total_z_distance_mm, 2),
                'time_s': round(sim_simp.total_time_seconds, 2)
            },
            'cursive': {
                'strokes': rs_cur.stroke_count,
                'lifts': val_cur.pen_lift_count,
                'draw_mm': round(val_cur.total_draw_distance_mm, 2),
                'rapid_mm': round(val_cur.total_rapid_distance_mm, 2),
                'z_mm': round(val_cur.total_z_distance_mm, 2),
                'time_s': round(sim_cur.total_time_seconds, 2)
            },
            'improvement': {
                'time_pct': round(time_impr, 1),
                'stroke_pct': round(stroke_impr, 1),
                'lift_pct': round(lift_impr, 1),
                'rapid_pct': round(rapid_impr, 1),
                'z_pct': round(z_impr, 1),
                'draw_pct': round(draw_chg, 1)
            },
            'conn_log': conn_log,
            'sim_segments_simp': sim_simp.segments,
            'sim_segments_cur': sim_cur.segments
        })
        
    # --- Generate Refined Seven-Word Comparison SVG ---
    svg_w = 320.0
    svg_h = y_start + len(words) * row_pitch + 15.0
    
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}mm" height="{svg_h}mm">',
        '<style>',
        '  .hdr { font-family: "Segoe UI", sans-serif; font-size: 6.5px; font-weight: bold; fill: #1a202c; }',
        '  .subhdr { font-family: "Segoe UI", sans-serif; font-size: 3.5px; fill: #718096; }',
        '  .colhead { font-family: "Segoe UI", sans-serif; font-size: 5px; font-weight: bold; fill: #2d3748; }',
        '  .wordlbl { font-family: "Segoe UI", sans-serif; font-size: 3.2px; fill: #718096; font-weight: 600; }',
        '  .baseline { stroke: #cbd5e0; stroke-width: 0.3; }',
        '  .waistline { stroke: #90cdf4; stroke-width: 0.2; stroke-dasharray: 1,1; }',
        '  .capline { stroke: #e2e8f0; stroke-width: 0.2; stroke-dasharray: 1,1; }',
        '  .s-stroke { fill: none; stroke: #c53030; stroke-width: 0.38; stroke-linecap: round; stroke-linejoin: round; }',
        '  .c-stroke { fill: none; stroke: #2b6cb0; stroke-width: 0.40; stroke-linecap: round; stroke-linejoin: round; }',
        '  .crossbar { fill: none; stroke: #3182ce; stroke-width: 0.40; stroke-linecap: round; stroke-linejoin: round; }',
        '  .marker { fill: #38a169; }',
        '</style>',
        f'<rect width="{svg_w}" height="{svg_h}" fill="#f8fafc"/>',
        '<text x="14" y="14" class="hdr">Phase 2B Refined Cursive Handwriting Benchmark</text>',
        '<text x="14" y="21" class="subhdr">Single-stroke geometry, normalized 4.5mm cap height, matched 2.9mm x-height, aligned baselines</text>',
        '<text x="14" y="30" class="colhead">Simplex (Red) — Detached Strokes</text>',
        '<text x="150" y="30" class="colhead">Refined Cursive (Blue) — Natural Connected Script</text>',
        f'<line x1="140" y1="24" x2="140" y2="{svg_h - 10}" stroke="#e2e8f0" stroke-width="0.6"/>'
    ]
    
    # Simplex Column
    for word, strokes, y_base in simplex_render_data:
        svg_parts.extend([
            f'<line x1="14" y1="{y_base}" x2="130" y2="{y_base}" class="baseline"/>',
            f'<line x1="14" y1="{y_base - 13.0*scale}" x2="130" y2="{y_base - 13.0*scale}" class="waistline"/>',
            f'<line x1="14" y1="{y_base - 20.0*scale}" x2="130" y2="{y_base - 20.0*scale}" class="capline"/>',
            f'<text x="14" y="{y_base - 6.5}" class="wordlbl">{word}</text>'
        ])
        for s in strokes:
            pts_str = " ".join(f"{p[0]},{p[1]}" for p in s)
            svg_parts.append(f'<polyline points="{pts_str}" class="s-stroke"/>')
            
    # Cursive Column
    for word, strokes, y_base, log in cursive_render_data:
        svg_parts.extend([
            f'<line x1="150" y1="{y_base}" x2="305" y2="{y_base}" class="baseline"/>',
            f'<line x1="150" y1="{y_base - 13.0*scale}" x2="305" y2="{y_base - 13.0*scale}" class="waistline"/>',
            f'<line x1="150" y1="{y_base - 20.0*scale}" x2="305" y2="{y_base - 20.0*scale}" class="capline"/>',
            f'<text x="150" y="{y_base - 6.5}" class="wordlbl">{word}</text>'
        ])
        for i, s in enumerate(strokes):
            pts_str = " ".join(f"{p[0]},{p[1]}" for p in s)
            svg_parts.append(f'<polyline points="{pts_str}" class="c-stroke"/>')
            # Mark stroke entry
            svg_parts.append(f'<circle cx="{s[0][0]}" cy="{s[0][1]}" r="0.25" class="marker"/>')
            
    svg_parts.append('</svg>')
    
    out_svg_path = Path("backend/tests/fixtures/refined_phase2b_7words_comparison.svg")
    out_svg_path.write_text("\n".join(svg_parts), encoding="utf-8")
    
    doc = fitz.open(stream="\n".join(svg_parts).encode('utf-8'), filetype='svg')
    pix = doc[0].get_pixmap(dpi=200)
    out_png_path = Path("backend/tests/fixtures/refined_phase2b_7words_comparison.png")
    pix.save(str(out_png_path))
    print(f"Saved Refined Comparison: {out_svg_path} and {out_png_path}")
    
    # Generate high-resolution zoomed crops of individual words
    img = Image.open(out_png_path)
    w_px, h_px = img.size
    px_per_mm = w_px / svg_w
    
    zoom_dir = Path("backend/tests/fixtures/crops_refined_phase2b")
    zoom_dir.mkdir(exist_ok=True)
    
    for i, (word, _, y_base, _) in enumerate(cursive_render_data):
        y_min_mm = y_base - 11.0
        y_max_mm = y_base + 9.0
        crop_box = (
            int(145.0 * px_per_mm),
            int(y_min_mm * px_per_mm),
            int(310.0 * px_per_mm),
            int(y_max_mm * px_per_mm)
        )
        crop_img = img.crop(crop_box)
        crop_path = zoom_dir / f"zoom_{word}.png"
        crop_img.save(str(crop_path))
        print(f"Saved crop: {crop_path}")
        
    return benchmark_data

if __name__ == '__main__':
    run_suite()

