import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path("backend").resolve()))

import cv2
import numpy as np
from PIL import Image

from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
from app.svg_generator.svg_service import SVGService
from app.models.schemas import SVGGenerationOptions

curves_dir = Path(r"C:\Users\addag\Downloads\CNC\curves")
out_dir = curves_dir / "vectorized_output"
out_dir.mkdir(parents=True, exist_ok=True)

files = [
    curves_dir / "1.jpg",
    curves_dir / "2.avif",
    curves_dir / "3.webp",
    curves_dir / "Ornate Butterfly Floral Filigree.png",
    curves_dir / "Ornate Peacock and Hibiscus Vines.png",
]

def render_strokes_canvas(strokes, w_px, h_px, dpi=96.0, stroke_thickness=1):
    canvas = np.full((h_px, w_px), 255, dtype=np.uint8)
    px_per_mm = dpi / 25.4
    for stroke in strokes:
        pts = []
        for p in stroke:
            px = int(round(p[0] * px_per_mm))
            py = int(round(p[1] * px_per_mm))
            pts.append([px, py])
        if len(pts) >= 2:
            if all(pt == pts[0] for pt in pts):
                cv2.circle(canvas, (pts[0][0], pts[0][1]), radius=1, color=0, thickness=-1)
            else:
                pts_np = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts_np], isClosed=False, color=0, thickness=stroke_thickness, lineType=cv2.LINE_AA)
        elif len(pts) == 1:
            cv2.circle(canvas, (pts[0][0], pts[0][1]), radius=1, color=0, thickness=-1)
    return canvas

def evaluate_curve_file(file_path: Path):
    stem = file_path.stem.replace(" ", "_")
    print(f"\n================ EVALUATING {file_path.name} ================")
    
    # Load via PIL to support avif/webp/png/jpg
    pil_img = Image.open(str(file_path)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    print(f"Dimensions: {w}x{h} px")

    # Binarize for GT
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, gt_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    gt_foreground = (gt_bin > 0)
    gt_count = np.sum(gt_foreground)
    print(f"Foreground pixels: {gt_count} ({gt_count/(w*h)*100:.2f}%)")

    results = {}
    for mode in ["outline", "centerline"]:
        config = VectorizationConfig(
            mode=mode,
            dpi=96.0,
            bezier_epsilon_mm=0.04,
            rdp_epsilon_mm=0.04,
            curve_fit_mode="bezier",
            min_component_area_px=2,
            max_spur_length_mm=0.15 if mode == "centerline" else 0.0,
        )
        vec = ImageVectorizer(config)
        t0 = time.perf_counter()
        res = vec.vectorize(img_bgr)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        print(f"\n--- Mode: {mode} ---")
        print(f"  Strokes: {res.stroke_count}")
        print(f"  Points:  {res.point_count}")
        print(f"  Time:    {dt_ms:.1f} ms")

        # Save SVG
        rendered_strokes = vec.to_rendered_strokes(res)
        svg_service = SVGService()
        svg_opts = SVGGenerationOptions(
            stroke_width_mm=0.25 if mode == "centerline" else 0.2,
            stroke_color="#000000",
            show_page_bounds=False,
            show_margins=False,
            show_rapid_travel=False,
        )
        svg_out = svg_service.generate(rendered_strokes, svg_opts)
        svg_path = out_dir / f"{stem}_{mode}.svg"
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_out.svg_content)
        print(f"  Saved SVG: {svg_path.name}")

        # Render 1x raster for comparison
        rendered = render_strokes_canvas(res.strokes, w, h, dpi=96.0, stroke_thickness=1)
        render_path = out_dir / f"{stem}_{mode}_render.png"
        cv2.imwrite(str(render_path), rendered)

        # Compute coverage
        rend_fg = (rendered < 240)
        intersection = np.logical_and(gt_foreground, rend_fg)
        union = np.logical_or(gt_foreground, rend_fg)

        if mode == "centerline":
            dist = cv2.distanceTransform((~rend_fg).astype(np.uint8), cv2.DIST_L2, 5)
            fg_dists = dist[gt_foreground]
            pct_within_3px = np.mean(fg_dists <= 3.5) * 100.0
            pct_within_6px = np.mean(fg_dists <= 6.0) * 100.0
            mean_dist = np.mean(fg_dists)
            print(f"  Envelope Coverage (<=3.5px): {pct_within_3px:.2f}%, (<=6px): {pct_within_6px:.2f}%")
            print(f"  Mean distance: {mean_dist:.2f} px")
        else:
            dist_to_gt = cv2.distanceTransform((~gt_foreground).astype(np.uint8), cv2.DIST_L2, 5)
            rend_dists = dist_to_gt[rend_fg]
            outline_match = np.mean(rend_dists <= 1.5) * 100.0 if len(rend_dists) > 0 else 0.0
            print(f"  Outline Boundary Fidelity (<=1.5px): {outline_match:.2f}%")

        results[mode] = {
            "res": res,
            "render": rendered,
            "svg_path": svg_path,
        }

    return results

if __name__ == "__main__":
    for f in files:
        if f.exists():
            evaluate_curve_file(f)

