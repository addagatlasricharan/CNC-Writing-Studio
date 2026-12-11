import io
from PIL import Image, ImageDraw

def render_raster_png(strokes, page_w_mm, page_h_mm, dpi=600, stroke_width_mm=0.35):
    px_w = int(round(page_w_mm * (dpi / 25.4)))
    px_h = int(round(page_h_mm * (dpi / 25.4)))
    img = Image.new("RGB", (px_w, px_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    scale = dpi / 25.4
    pen_px = max(1, int(round(stroke_width_mm * scale)))

    for stroke in strokes:
        if len(stroke) < 2:
            continue
        pixel_pts = [(int(round(pt[0] * scale)), int(round(pt[1] * scale))) for pt in stroke]
        draw.line(pixel_pts, fill=(2, 132, 199), width=pen_px, joint="round")

    buf = io.BytesIO()
    img.save(buf, format="PNG", dpi=(dpi, dpi))
    return px_w, px_h, buf.getvalue()

test_strokes = [[[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0], [10.0, 10.0]]]
for dpi in (300, 600, 800):
    w, h, data = render_raster_png(test_strokes, 210.0, 297.0, dpi=dpi)
    print(f"DPI {dpi}: {w}x{h} px, {len(data)} bytes PNG")

