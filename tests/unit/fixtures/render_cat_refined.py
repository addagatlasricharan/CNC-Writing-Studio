import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "backend"))
sys.path.insert(0, str(root_dir / "tests" / "unit"))

import fitz
from app.services.pipeline_manager import PipelineManager
from app.models.schemas import FullPipelineRequest, DocumentInput, RenderingOptions, MachineSettings
from fixtures.test_refined_cursive import render_refined_word

def render_cat_preview():
    pm = PipelineManager()
    scale = 0.225
    
    # 1. Simplex 'cat'
    req = FullPipelineRequest(
        document=DocumentInput(text='cat', file_type='raw_text'),
        rendering=RenderingOptions(),
        machine=MachineSettings()
    )
    req.rendering.style.font_size_mm = 4.5
    req.rendering.style.font_family = 'hershey_simplex'
    req.rendering.humanize.enabled = False
    resp_simp = pm.run_full_pipeline(req)
    
    # 2. Refined Cursive 'cat'
    y_base_cur = 28.0
    strokes_cur, _, log_cur = render_refined_word('cat', scale=scale, x_start=20.0, y_base=y_base_cur)
    
    svg_w = 120.0
    svg_h = 45.0
    
    # Simplex baseline is at Y = 28.0 in DocumentProcessor
    y_base_simp = 14.0
    
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}mm" height="{svg_h}mm">',
        '<style>',
        '  .hdr { font-family: "Segoe UI", sans-serif; font-size: 3.5px; font-weight: bold; fill: #1a202c; }',
        '  .lbl { font-family: "Segoe UI", sans-serif; font-size: 2.8px; font-weight: bold; fill: #4a5568; }',
        '  .guideline { stroke: #e2e8f0; stroke-width: 0.15; stroke-dasharray: 1,1; }',
        '  .baseline { stroke: #cbd5e0; stroke-width: 0.25; }',
        '  .waistline { stroke: #90cdf4; stroke-width: 0.2; stroke-dasharray: 1,1; }',
        '  .t-ascender { stroke: #fed7d7; stroke-width: 0.2; stroke-dasharray: 1,1; }',
        '  .s-stroke { fill: none; stroke: #c53030; stroke-width: 0.35; stroke-linecap: round; stroke-linejoin: round; }',
        '  .c-stroke { fill: none; stroke: #2b6cb0; stroke-width: 0.38; stroke-linecap: round; stroke-linejoin: round; }',
        '  .crossbar { fill: none; stroke: #3182ce; stroke-width: 0.38; stroke-linecap: round; stroke-linejoin: round; }',
        '  .marker { fill: #38a169; }',
        '</style>',
        f'<rect width="{svg_w}" height="{svg_h}" fill="#ffffff"/>',
        '<text x="8" y="6" class="hdr">Phase 2B Refined Cursive Anatomy: "cat"</text>',
        
        # Simplex row
        f'<line x1="8" y1="{y_base_simp}" x2="110" y2="{y_base_simp}" class="baseline"/>',
        f'<line x1="8" y1="{y_base_simp - 13.0*scale}" x2="110" y2="{y_base_simp - 13.0*scale}" class="waistline"/>',
        f'<line x1="8" y1="{y_base_simp - 20.0*scale}" x2="110" y2="{y_base_simp - 20.0*scale}" class="guideline"/>',
        f'<text x="8" y="{y_base_simp - 5.0}" class="lbl">Simplex (Red) — 5 strokes, 5 pen lifts</text>',
    ]
    
    # Draw Simplex shifted to y=14.0
    for s in resp_simp.rendered.strokes:
        shifted = [(round(p[0] - 12.0, 3), round(p[1] - 14.0, 3)) for p in s]
        pts_str = " ".join(f"{p[0]},{p[1]}" for p in shifted)
        svg_parts.append(f'<polyline points="{pts_str}" class="s-stroke"/>')
        
    # Cursive row
    y_cur_row = 32.0
    svg_parts.extend([
        f'<line x1="8" y1="{y_cur_row}" x2="110" y2="{y_cur_row}" class="baseline"/>',
        f'<line x1="8" y1="{y_cur_row - 13.0*scale}" x2="110" y2="{y_cur_row - 13.0*scale}" class="waistline"/>',
        f'<line x1="8" y1="{y_cur_row - 17.0*scale}" x2="110" y2="{y_cur_row - 17.0*scale}" class="t-ascender"/>',
        f'<line x1="8" y1="{y_cur_row - 20.0*scale}" x2="110" y2="{y_cur_row - 20.0*scale}" class="guideline"/>',
        f'<text x="8" y="{y_cur_row - 5.5}" class="lbl">Refined Cursive (Blue) — 2 strokes, 2 pen lifts (Continuous "cat" body + delayed crossbar)</text>',
    ])
    
    # Draw Cursive shifted to y=32.0
    for i, s in enumerate(strokes_cur):
        shifted = [(round(p[0] - 12.0, 3), round(p[1] + (y_cur_row - y_base_cur), 3)) for p in s]
        pts_str = " ".join(f"{p[0]},{p[1]}" for p in shifted)
        cls = "c-stroke" if i == 0 else "crossbar"
        svg_parts.append(f'<polyline points="{pts_str}" class="{cls}"/>')
        # Plunge marker
        svg_parts.append(f'<circle cx="{shifted[0][0]}" cy="{shifted[0][1]}" r="0.25" class="marker"/>')
        
    svg_parts.append('</svg>')
    
    svg_text = "\n".join(svg_parts)
    out_svg = Path("backend/tests/fixtures/refined_cat_preview.svg")
    out_svg.write_text(svg_text, encoding="utf-8")
    
    doc = fitz.open(stream=svg_text.encode('utf-8'), filetype='svg')
    pix = doc[0].get_pixmap(dpi=300)
    out_png = Path("backend/tests/fixtures/refined_cat_preview.png")
    pix.save(str(out_png))
    print(f"Rendered refined 'cat' preview to: {out_svg} and {out_png}")

if __name__ == '__main__':
    render_cat_preview()

