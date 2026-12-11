import sys
import time
import shutil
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

artifact_dir = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\curves_eval")
artifact_dir.mkdir(parents=True, exist_ok=True)

files = [
    curves_dir / "1.jpg",
    curves_dir / "2.avif",
    curves_dir / "3.webp",
    curves_dir / "Ornate Butterfly Floral Filigree.png",
    curves_dir / "Ornate Peacock and Hibiscus Vines.png",
]

# Dedicated ROIs for intricate zoom comparisons: (ymin_ratio, xmin_ratio, ymax_ratio, xmax_ratio)
rois = {
    "1.jpg": (0.28, 0.35, 0.65, 0.65),
    "2.avif": (0.30, 0.35, 0.60, 0.65),
    "3.webp": (0.35, 0.40, 0.55, 0.60),
    "Ornate Butterfly Floral Filigree.png": (0.22, 0.45, 0.45, 0.75), # Butterfly wing spiral filigree
    "Ornate Peacock and Hibiscus Vines.png": (0.15, 0.40, 0.38, 0.70), # Peacock crest & floral curls
}

def render_zoom_comparison(
    name_stem: str,
    img_bgr: np.ndarray,
    res_outline,
    res_centerline,
    roi_coords,
    zoom_factor: int = 4,
):
    h, w = img_bgr.shape[:2]
    y1, x1 = int(roi_coords[0] * h), int(roi_coords[1] * w)
    y2, x2 = int(roi_coords[2] * h), int(roi_coords[3] * w)
    crop_w = x2 - x1
    crop_h = y2 - y1

    # 1. Input crop from original raster
    crop_orig = img_bgr[y1:y2, x1:x2].copy()

    # Calculate scale factor for coordinate mapping
    scale_out = res_outline.scale_factor
    px_per_mm_out = (96.0 / 25.4) / scale_out

    scale_cent = res_centerline.scale_factor
    px_per_mm_cent = (96.0 / 25.4) / scale_cent

    # 2. Output vector rendered at original 1x scale
    canvas_1x = np.full((h, w, 3), 255, dtype=np.uint8)
    for st in res_outline.strokes:
        pts = [[int(round(p[0] * px_per_mm_out)), int(round(p[1] * px_per_mm_out))] for p in st]
        if len(pts) >= 2:
            pts_np = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas_1x, [pts_np], False, (0, 0, 0), 1, cv2.LINE_AA)
        elif len(pts) == 1:
            cv2.circle(canvas_1x, (pts[0][0], pts[0][1]), radius=1, color=(0, 0, 0), thickness=-1)
    crop_vec_1x = canvas_1x[y1:y2, x1:x2].copy()

    # 3. Output vector rendered at ZOOMED scale (crystal clear continuous curves)
    zoom_w = crop_w * zoom_factor
    zoom_h = crop_h * zoom_factor
    canvas_zoom = np.full((zoom_h, zoom_w, 3), 255, dtype=np.uint8)

    for st in res_outline.strokes:
        pts_zoom = []
        for p in st:
            px = p[0] * px_per_mm_out
            py = p[1] * px_per_mm_out
            zx = (px - x1) * zoom_factor
            zy = (py - y1) * zoom_factor
            pts_zoom.append([int(round(zx)), int(round(zy))])
        if len(pts_zoom) >= 2:
            pts_np = np.array(pts_zoom, dtype=np.int32).reshape((-1, 1, 2))
            # Smooth anti-aliased line with thickness 2 in zoomed space
            cv2.polylines(canvas_zoom, [pts_np], False, (10, 10, 10), max(2, zoom_factor // 2), cv2.LINE_AA)
        elif len(pts_zoom) == 1:
            cv2.circle(canvas_zoom, (pts_zoom[0][0], pts_zoom[0][1]), radius=max(2, zoom_factor // 2), color=(10, 10, 10), thickness=-1)

    # Standardize heights for side-by-side presentation
    crop_orig_enlarged = cv2.resize(crop_orig, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)
    crop_vec_1x_enlarged = cv2.resize(crop_vec_1x, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)

    def add_header(img_panel, title, subtitle=""):
        header = np.full((52, img_panel.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(header, title, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
        if subtitle:
            cv2.putText(header, subtitle, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 90, 90), 1, cv2.LINE_AA)
        return np.vstack([header, img_panel])

    p1 = add_header(crop_orig_enlarged, "1. INPUT (Original Raster)", "Nearest-neighbor enlarged (visible pixels/blur)")
    p2 = add_header(crop_vec_1x_enlarged, "2. OUTPUT (Original Vector Scale)", "Rendered from SVG vector at 1x resolution")
    p3 = add_header(canvas_zoom, f"3. OUTPUT (Vector Zoomed {zoom_factor}x)", "Mathematically smooth, crystal clear Bezier curves")

    sep = np.full((p1.shape[0], 6, 3), 210, dtype=np.uint8)
    comparison = np.hstack([p1, sep, p2, sep, p3])

    comp_path = out_dir / f"{name_stem}_zoom_comparison.png"
    cv2.imwrite(str(comp_path), comparison)
    shutil.copy2(comp_path, artifact_dir / comp_path.name)
    print(f"  Generated 3-panel zoom comparison: {comp_path.name}")
    return comp_path

def evaluate_and_train_file(file_path: Path):
    name_stem = file_path.stem.replace(" ", "_")
    print(f"\n================ EVALUATING {file_path.name} ================")
    t_start = time.perf_counter()

    pil_img = Image.open(str(file_path)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    print(f"Dimensions: {w}x{h} px")

    # Binarize for ground truth
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, gt_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    gt_foreground = (gt_bin > 0)
    gt_count = np.sum(gt_foreground)
    print(f"Foreground pixels: {gt_count} ({gt_count / (w * h) * 100:.2f}%)")

    # 1. Mode A: Outline
    cfg_outline = VectorizationConfig(
        mode="outline",
        dpi=96.0,
        blur_kernel_size=1,
        bezier_epsilon_mm=0.03,
        rdp_epsilon_mm=0.03,
        curve_fit_mode="bezier",
        min_component_area_px=1,
    )
    vec_out = ImageVectorizer(cfg_outline)
    t0 = time.perf_counter()
    res_outline = vec_out.vectorize(img_bgr)
    t_out_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\n--- Outline Mode ---")
    print(f"  Strokes: {res_outline.stroke_count}")
    print(f"  Points:  {res_outline.point_count}")
    print(f"  Scale:   {res_outline.scale_factor}")
    print(f"  Time:    {t_out_ms:.1f} ms")

    # Save Outline SVG
    rend_strokes_out = vec_out.to_rendered_strokes(res_outline)
    svg_service = SVGService()
    svg_opts_out = SVGGenerationOptions(
        stroke_width_mm=0.2,
        stroke_color="#000000",
        show_page_bounds=False,
        show_margins=False,
        show_rapid_travel=False,
    )
    svg_out_content = svg_service.generate(rend_strokes_out, svg_opts_out)
    svg_out_file = out_dir / f"{name_stem}_outline.svg"
    with open(svg_out_file, "w", encoding="utf-8") as f:
        f.write(svg_out_content.svg_content)
    shutil.copy2(svg_out_file, artifact_dir / svg_out_file.name)
    print(f"  Saved SVG: {svg_out_file.name}")

    # 2. Mode B: Centerline with Adaptive Infill
    cfg_centerline = VectorizationConfig(
        mode="centerline",
        dpi=96.0,
        blur_kernel_size=1,
        bezier_epsilon_mm=0.04,
        rdp_epsilon_mm=0.04,
        curve_fit_mode="bezier",
        min_component_area_px=1,
        max_spur_length_mm=0.15,
        adaptive_infill=True,
        max_infill_passes=10,
    )
    vec_cent = ImageVectorizer(cfg_centerline)
    t0 = time.perf_counter()
    res_centerline = vec_cent.vectorize(img_bgr)
    t_cent_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\n--- Centerline Mode ---")
    print(f"  Strokes: {res_centerline.stroke_count}")
    print(f"  Points:  {res_centerline.point_count}")
    print(f"  Scale:   {res_centerline.scale_factor}")
    print(f"  Time:    {t_cent_ms:.1f} ms")

    # Save Centerline SVG
    rend_strokes_cent = vec_cent.to_rendered_strokes(res_centerline)
    svg_opts_cent = SVGGenerationOptions(
        stroke_width_mm=0.3,
        stroke_color="#000000",
        show_page_bounds=False,
        show_margins=False,
        show_rapid_travel=False,
    )
    svg_cent_content = svg_service.generate(rend_strokes_cent, svg_opts_cent)
    svg_cent_file = out_dir / f"{name_stem}_centerline.svg"
    with open(svg_cent_file, "w", encoding="utf-8") as f:
        f.write(svg_cent_content.svg_content)
    shutil.copy2(svg_cent_file, artifact_dir / svg_cent_file.name)
    print(f"  Saved SVG: {svg_cent_file.name}")

    # Accuracy Metrics (using unscaled pixel mapping)
    px_per_mm_out = (96.0 / 25.4) / res_outline.scale_factor
    canvas_out = np.full((h, w), 255, dtype=np.uint8)
    for st in res_outline.strokes:
        pts = [[int(round(p[0] * px_per_mm_out)), int(round(p[1] * px_per_mm_out))] for p in st]
        if len(pts) >= 2:
            cv2.polylines(canvas_out, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, 0, 1)
        elif len(pts) == 1:
            cv2.circle(canvas_out, (pts[0][0], pts[0][1]), radius=1, color=0, thickness=-1)

    dist_to_gt = cv2.distanceTransform((~gt_foreground).astype(np.uint8), cv2.DIST_L2, 5)
    rend_fg = (canvas_out < 240)
    rend_dists = dist_to_gt[rend_fg]
    outline_fidelity = np.mean(rend_dists <= 1.5) * 100.0 if len(rend_dists) > 0 else 0.0
    print(f"  Outline Boundary Fidelity (<=1.5px): {outline_fidelity:.2f}%")

    # Centerline distance transform
    px_per_mm_cent = (96.0 / 25.4) / res_centerline.scale_factor
    canvas_cent = np.full((h, w), 255, dtype=np.uint8)
    for st in res_centerline.strokes:
        pts = [[int(round(p[0] * px_per_mm_cent)), int(round(p[1] * px_per_mm_cent))] for p in st]
        if len(pts) >= 2:
            cv2.polylines(canvas_cent, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, 0, 1)
        elif len(pts) == 1:
            cv2.circle(canvas_cent, (pts[0][0], pts[0][1]), radius=1, color=0, thickness=-1)

    dist_cent = cv2.distanceTransform((~(canvas_cent < 240)).astype(np.uint8), cv2.DIST_L2, 5)
    fg_dists = dist_cent[gt_foreground]
    pct_within_3px = np.mean(fg_dists <= 3.5) * 100.0
    pct_within_6px = np.mean(fg_dists <= 6.0) * 100.0
    mean_dist = np.mean(fg_dists)
    print(f"  Centerline Envelope (<=3.5px): {pct_within_3px:.2f}%, (<=6px): {pct_within_6px:.2f}%")
    print(f"  Centerline Mean Distance: {mean_dist:.2f} px")

    # 3. Generate Zoom-Level Comparison
    roi_coords = rois.get(file_path.name, (0.3, 0.3, 0.6, 0.6))
    render_zoom_comparison(name_stem, img_bgr, res_outline, res_centerline, roi_coords, zoom_factor=4)

    print(f"Completed {file_path.name} in {time.perf_counter() - t_start:.2f}s")
    return {
        "name": file_path.name,
        "outline_fidelity": outline_fidelity,
        "centerline_coverage_3px": pct_within_3px,
        "centerline_coverage_6px": pct_within_6px,
        "mean_dist": mean_dist,
        "strokes_out": res_outline.stroke_count,
        "pts_out": res_outline.point_count,
        "strokes_cent": res_centerline.stroke_count,
        "pts_cent": res_centerline.point_count,
    }

def main():
    summary_results = []
    for f in files:
        if f.exists():
            res = evaluate_and_train_file(f)
            summary_results.append(res)
    print("\n================ FINAL SUMMARY ================")
    for s in summary_results:
        print(f"{s['name']}: Outline Fidelity={s['outline_fidelity']:.2f}%, Centerline Env(<=3.5px)={s['centerline_coverage_3px']:.2f}%, (<=6px)={s['centerline_coverage_6px']:.2f}%, MeanErr={s['mean_dist']:.2f}px")

if __name__ == "__main__":
    main()

