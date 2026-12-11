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
from fixtures.test_phase2b_complete import (
    CURSIVE_GLYPHS, ConnectionSafetyEngine, render_cursive_word
)

def run_suite():
    words = ['cat', 'hello', 'minimum', 'beautiful', 'quick', 'jumping', 'programming']
    
    pm = PipelineManager()
    gcode_svc = GCodeService()
    sim_svc = ToolpathSimulator()
    machine = MachineSettings()
    scale = 0.225  # 4.5mm font size / 20.0 cap height
    
    results = []
    
    # Storage for SVG drawing
    cursive_words_data = []
    simplex_words_data = []
    
    y_cursor_cursive = 35.0
    y_cursor_simplex = 35.0
    
    for word in words:
        print(f"\n--- Processing: '{word}' ---")
        
        # 1. Simplex Pipeline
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
        
        # Shift Simplex strokes to stack nicely in preview
        shifted_simp_strokes = []
        for s in resp_simp.rendered.strokes:
            shifted_simp_strokes.append([(round(p[0] + 5.0, 3), round(p[1] + (y_cursor_simplex - 30.0), 3)) for p in s])
        simplex_words_data.append((word, shifted_simp_strokes, y_cursor_simplex))
        y_cursor_simplex += 22.0
        
        # 2. Cursive Pipeline
        cur_strokes, x_end, conn_log = render_cursive_word(
            word=word, scale=scale, x_start=15.0, y_base=y_cursor_cursive
        )
        all_pts = [p for s in cur_strokes for p in s]
        x_coords = [p[0] for p in all_pts]
        y_coords = [p[1] for p in all_pts]
        bounds = BoundingBox(
            x_min=min(x_coords), y_min=min(y_coords), x_max=max(x_coords), y_max=max(y_coords)
        )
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
        val_cur = gcode_cur.validation
        
        cursive_words_data.append((word, cur_strokes, y_cursor_cursive, conn_log))
        y_cursor_cursive += 22.0
        
        # Compute metrics & improvements
        # % change = (Simplex - Cursive) / Simplex * 100
        time_impr = (sim_simp.total_time_seconds - sim_cur.total_time_seconds) / sim_simp.total_time_seconds * 100.0
        stroke_impr = (resp_simp.rendered.stroke_count - rs_cur.stroke_count) / resp_simp.rendered.stroke_count * 100.0
        lift_impr = (val_simp.pen_lift_count - val_cur.pen_lift_count) / val_simp.pen_lift_count * 100.0
        rapid_impr = (val_simp.total_rapid_distance_mm - val_cur.total_rapid_distance_mm) / val_simp.total_rapid_distance_mm * 100.0
        z_impr = (val_simp.total_z_distance_mm - val_cur.total_z_distance_mm) / val_simp.total_z_distance_mm * 100.0
        
        item = {
            'word': word,
            'simplex': {
                'strokes': resp_simp.rendered.stroke_count,
                'lifts': val_simp.pen_lift_count,
                'draw_mm': val_simp.total_draw_distance_mm,
                'rapid_mm': val_simp.total_rapid_distance_mm,
                'z_mm': val_simp.total_z_distance_mm,
                'time_s': sim_simp.total_time_seconds
            },
            'cursive': {
                'strokes': rs_cur.stroke_count,
                'lifts': val_cur.pen_lift_count,
                'draw_mm': val_cur.total_draw_distance_mm,
                'rapid_mm': val_cur.total_rapid_distance_mm,
                'z_mm': val_cur.total_z_distance_mm,
                'time_s': sim_cur.total_time_seconds
            },
            'improvement': {
                'time_pct': time_impr,
                'stroke_pct': stroke_impr,
                'lift_pct': lift_impr,
                'rapid_pct': rapid_impr,
                'z_pct': z_impr
            },
            'conn_log': conn_log
        }
        results.append(item)
        print(f"  Simplex: strokes={item['simplex']['strokes']}, lifts={item['simplex']['lifts']}, time={item['simplex']['time_s']:.2f}s")
        print(f"  Cursive: strokes={item['cursive']['strokes']}, lifts={item['cursive']['lifts']}, time={item['cursive']['time_s']:.2f}s")
        print(f"  Improvement: Time: {time_impr:.1f}%, Strokes: {stroke_impr:.1f}%, Lifts: {lift_impr:.1f}%, Z: {z_impr:.1f}%")
        
    # --- Generate Comparison SVG ---
    svg_w = 320.0
    svg_h = max(y_cursor_cursive, y_cursor_simplex) + 20.0
    
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}mm" height="{svg_h}mm">',
        '<style>',
        '  .label { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 5.5px; fill: #4a5568; font-weight: bold; }',
        '  .sublabel { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 3.5px; fill: #718096; }',
        '  .header { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 7px; fill: #1a202c; font-weight: bold; }',
        '  .grid { stroke: #e2e8f0; stroke-width: 0.25; stroke-dasharray: 2,2; }',
        '  .baseline { stroke: #cbd5e0; stroke-width: 0.35; stroke-dasharray: 1,1; }',
        '  .waistline { stroke: #e2e8f0; stroke-width: 0.25; stroke-dasharray: 1,1; }',
        '  .s-stroke { fill: none; stroke: #c53030; stroke-width: 0.38; stroke-linecap: round; stroke-linejoin: round; }',
        '  .c-stroke { fill: none; stroke: #2b6cb0; stroke-width: 0.42; stroke-linecap: round; stroke-linejoin: round; }',
        '  .pen-marker { fill: #319795; }',
        '</style>',
        f'<rect width="{svg_w}" height="{svg_h}" fill="#f7fafc"/>',
        '<text x="15" y="14" class="header">Phase 2B Cursive vs Simplex Handwriting Benchmark</text>',
        '<text x="15" y="21" class="sublabel">Single-stroke geometry, contextual ligatures, connection safety engine, 4.5mm font size</text>',
        '<text x="20" y="29" class="label">Simplex (Red)</text>',
        '<text x="140" y="29" class="label">Genuine Cursive with Connection Engine (Blue)</text>',
        f'<line x1="125" y1="24" x2="125" y2="{svg_h-10}" stroke="#e2e8f0" stroke-width="0.7"/>'
    ]
    
    # Draw Simplex side
    for word, strokes, y_base in simplex_words_data:
        svg_parts.append(f'<line x1="15" y1="{y_base}" x2="115" y2="{y_base}" class="baseline"/>')
        svg_parts.append(f'<line x1="15" y1="{y_base - 4.5*0.5}" x2="115" y2="{y_base - 4.5*0.5}" class="waistline"/>')
        svg_parts.append(f'<text x="15" y="{y_base - 6.0}" class="sublabel">{word} (Simplex)</text>')
        for s in strokes:
            pts_str = " ".join(f"{p[0]},{p[1]}" for p in s)
            svg_parts.append(f'<polyline points="{pts_str}" class="s-stroke"/>')
            
    # Draw Cursive side
    for word, strokes, y_base, log in cursive_words_data:
        x_shift = 125.0
        svg_parts.append(f'<line x1="{x_shift+15}" y1="{y_base}" x2="{x_shift+175}" y2="{y_base}" class="baseline"/>')
        svg_parts.append(f'<line x1="{x_shift+15}" y1="{y_base - 4.5*0.5}" x2="{x_shift+175}" y2="{y_base - 4.5*0.5}" class="waistline"/>')
        svg_parts.append(f'<text x="{x_shift+15}" y="{y_base - 6.0}" class="sublabel">{word} (Cursive)</text>')
        for s in strokes:
            shifted = [(p[0] + x_shift, p[1]) for p in s]
            pts_str = " ".join(f"{p[0]},{p[1]}" for p in shifted)
            svg_parts.append(f'<polyline points="{pts_str}" class="c-stroke"/>')
            # Mark stroke start/end
            svg_parts.append(f'<circle cx="{shifted[0][0]}" cy="{shifted[0][1]}" r="0.3" class="pen-marker"/>')
            
    svg_parts.append('</svg>')
    
    out_svg_path = Path("backend/tests/fixtures/prototype_phase2b_7words_comparison.svg")
    out_svg_path.write_text("\n".join(svg_parts), encoding="utf-8")
    print(f"\nSaved SVG comparison to: {out_svg_path}")
    
    # Render high-res PNG via PyMuPDF
    doc = fitz.open(stream="\n".join(svg_parts).encode('utf-8'), filetype='svg')
    page = doc[0]
    pix = page.get_pixmap(dpi=200)
    out_png_path = Path("backend/tests/fixtures/prototype_phase2b_7words_comparison.png")
    pix.save(str(out_png_path))
    print(f"Rendered 200 DPI PNG to: {out_png_path}")
    
    # Generate high-resolution zoomed crops of individual words
    img = Image.open(out_png_path)
    w_px, h_px = img.size
    px_per_mm = w_px / svg_w
    
    zoom_dir = Path("backend/tests/fixtures/crops_phase2b")
    zoom_dir.mkdir(exist_ok=True)
    
    for i, (word, _, y_base, _) in enumerate(cursive_words_data):
        y_min_mm = y_base - 10.0
        y_max_mm = y_base + 10.0
        crop_box = (
            int(130.0 * px_per_mm),
            int(y_min_mm * px_per_mm),
            int(300.0 * px_per_mm),
            int(y_max_mm * px_per_mm)
        )
        crop_img = img.crop(crop_box)
        crop_path = zoom_dir / f"zoom_{word}.png"
        crop_img.save(str(crop_path))
        print(f"Saved zoomed crop: {crop_path}")
        
    return results

if __name__ == '__main__':
    run_suite()
