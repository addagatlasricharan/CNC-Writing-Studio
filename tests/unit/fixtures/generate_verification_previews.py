import sys
from pathlib import Path
sys.path.insert(0, 'backend')
from app.services.pipeline_manager import PipelineManager
from app.models.schemas import FullPipelineRequest
import fitz
from PIL import Image

pm = PipelineManager()

comparison_text = (
    "UPPERCASE: ABCDEFGHIJKLMNOPQRSTUVWXYZ\n"
    "LOWERCASE: abcdefghijklmnopqrstuvwxyz\n"
    "DIGITS: 0123456789\n"
    "PUNCTUATION: . , ! ? : ; - _ / ( ) ' \"\n"
    "CURVED GLYPHS: O C S U a e g o c s u b d p q\n"
    "SHARP CORNERS: A E L M N V W Z 1 4 7\n"
    "The Quick Brown Fox Jumps Over 10 Lazy Dogs!\n"
    "CNC Handwriting Studio - Smooth Curves and Sharp Geometry."
)

req = FullPipelineRequest(
    document={"text": comparison_text},
    rendering={
        "style": {"font_family": "hershey_simplex", "font_size_mm": 4.5, "line_spacing_mm": 7.5},
        "humanize": {"enabled": False}
    },
    svg={"stroke_color": "#0f172a", "stroke_width_mm": 0.35, "show_page_bounds": True, "show_margins": True},
    machine={"pen_mechanism": "z_axis"}
)
res = pm.run_full_pipeline(req)

out_dir = Path("backend/tests/fixtures")
out_dir.mkdir(parents=True, exist_ok=True)
svg_path = out_dir / "verification_preview.svg"
with open(svg_path, "w", encoding="utf-8") as f:
    f.write(res.svg.svg_content)
print(f"Generated SVG: {svg_path} ({len(res.svg.svg_content)} bytes)")

# Render SVG to high-res PNG (200 DPI)
doc = fitz.open(str(svg_path))
page = doc[0]
pix = page.get_pixmap(dpi=200)
png_path = out_dir / "verification_preview_full.png"
pix.save(str(png_path))
print(f"Rendered full PNG: {png_path} ({pix.width}x{pix.height})")

# Generate zoomed crops for inspection using Pillow
img = Image.open(png_path)
mm_to_px = 200.0 / 25.4
crop_x1 = int(22.0 * mm_to_px)
crop_y1 = int(22.0 * mm_to_px)
crop_x2 = int(195.0 * mm_to_px)
crop_y2 = int(95.0 * mm_to_px)

crop_text = img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
crop_path = out_dir / "verification_preview_crop.png"
crop_text.save(str(crop_path))
print(f"Saved cropped text preview: {crop_path} ({crop_text.width}x{crop_text.height})")

# Zoomed crops for Curved and Sharp glyphs:
y_curved = int(50.0 * mm_to_px)
crop_curves = img.crop((crop_x1, y_curved, int(160.0 * mm_to_px), y_curved + int(10.0 * mm_to_px)))
crop_curves_path = out_dir / "verification_preview_curves_zoom.png"
crop_curves.save(str(crop_curves_path))

y_sharp = int(58.0 * mm_to_px)
crop_sharp = img.crop((crop_x1, y_sharp, int(150.0 * mm_to_px), y_sharp + int(10.0 * mm_to_px)))
crop_sharp_path = out_dir / "verification_preview_sharp_zoom.png"
crop_sharp.save(str(crop_sharp_path))

y_digits = int(36.0 * mm_to_px)
crop_digits = img.crop((crop_x1, y_digits, int(115.0 * mm_to_px), y_digits + int(10.0 * mm_to_px)))
crop_digits_path = out_dir / "verification_preview_digits_zoom.png"
crop_digits.save(str(crop_digits_path))

# Check parity with simulator
print("\n=== GEOMETRY & TIMING VERIFICATION ===")
print(f"GCode validation draw dist: {res.gcode.validation.total_draw_distance_mm:.2f} mm")
print(f"Simulator draw dist:        {res.simulation.total_draw_distance_mm:.2f} mm")
print(f"Draw distance difference:   {abs(res.gcode.validation.total_draw_distance_mm - res.simulation.total_draw_distance_mm):.4f} mm")
print(f"GCode estimated time:       {res.gcode.validation.estimated_draw_time_seconds:.2f} s")
print(f"Simulator total time:       {res.simulation.total_time_seconds:.2f} s")
print(f"Stroke count:               {res.gcode.validation.pen_lift_count} (Sim: {res.simulation.stroke_count})")
print(f"Total Z distance:           {res.gcode.validation.total_z_distance_mm:.2f} mm (Sim: {res.simulation.total_z_distance_mm:.2f} mm)")

assert abs(res.gcode.validation.total_draw_distance_mm - res.simulation.total_draw_distance_mm) < 0.1
assert abs(res.gcode.validation.estimated_draw_time_seconds - res.simulation.total_time_seconds) <= 0.05 * res.simulation.total_time_seconds
print("All verifications PASSED!")

