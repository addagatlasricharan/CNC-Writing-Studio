import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path("backend").resolve()))

import cv2
import numpy as np
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
from app.svg_generator.svg_service import SVGService
from app.models.schemas import SVGGenerationOptions

# Images to evaluate
images = {
    "doc_card": Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1793636718745_10609148.png"),
    "gear_mech": Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1793636718989_7e049db2.jpg"),
    "isometric_cad": Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1793636718931_3cca58ea.jpg"),
    "flowchart": Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1793636718931_1c1c3f83.jpg"),
}

output_dir = Path("scratch/vector_eval")
output_dir.mkdir(parents=True, exist_ok=True)

def render_strokes_to_canvas(strokes, w_px, h_px, dpi=96.0, stroke_thickness=1):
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

def evaluate_image(name, img_path):
    print(f"\n================ EVALUATING {name} ================")
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Error loading {img_path}")
        return
    h, w = img.shape[:2]
    print(f"Dimensions: {w}x{h} px")

    # Binarize original image for ground-truth comparison
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Otsu thresholding
    _, gt_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    gt_foreground = (gt_bin > 0)
    gt_count = np.sum(gt_foreground)
    print(f"Ground truth foreground pixels: {gt_count}")

    for mode in ["outline", "centerline"]:
        config = VectorizationConfig(
            mode=mode,
            dpi=96.0,
            bezier_epsilon_mm=0.08,
            rdp_epsilon_mm=0.08,
            curve_fit_mode="bezier",
            min_component_area_px=2,
            max_spur_length_mm=0.2 if mode == "centerline" else 0.0,
        )
        vec = ImageVectorizer(config)
        t0 = time.perf_counter()
        res = vec.vectorize(img)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n--- Mode: {mode} ---")
        print(f"  Strokes: {res.stroke_count}")
        print(f"  Total points: {sum(len(s) for s in res.strokes)}")
        print(f"  Time: {dt_ms:.1f} ms")

        # Save SVG
        rendered_strokes = vec.to_rendered_strokes(res)
        svg_service = SVGService()
        svg_opts = SVGGenerationOptions(
            stroke_width_mm=0.3,
            stroke_color="#000000",
            show_page_bounds=False,
            show_margins=False,
            show_rapid_travel=False,
        )
        svg_out = svg_service.generate(rendered_strokes, svg_opts)
        svg_file = output_dir / f"{name}_{mode}.svg"
        with open(svg_file, "w", encoding="utf-8") as f:
            f.write(svg_out.svg_content)

        # Render to raster matching original dimensions
        thickness = 1 if mode == "centerline" else 1
        rendered = render_strokes_to_canvas(res.strokes, w, h, dpi=96.0, stroke_thickness=thickness)
        cv2.imwrite(str(output_dir / f"{name}_{mode}_render.png"), rendered)

        # Compute metric: IoU / Dice
        rend_foreground = (rendered < 240)
        intersection = np.logical_and(gt_foreground, rend_foreground)
        union = np.logical_or(gt_foreground, rend_foreground)
        
        # In centerline mode, compute both morphological coverage, distance transform, and component recall
        if mode == "centerline":
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            rend_dilated = cv2.dilate(rend_foreground.astype(np.uint8), kernel) > 0
            cov_inter = np.logical_and(gt_foreground, rend_dilated)
            coverage = np.sum(cov_inter) / max(1, gt_count)
            
            # Distance transform
            dist = cv2.distanceTransform((~rend_foreground).astype(np.uint8), cv2.DIST_L2, 5)
            fg_dists = dist[gt_foreground]
            pct_within_3px = np.mean(fg_dists <= 3.5) * 100.0
            pct_within_6px = np.mean(fg_dists <= 6.0) * 100.0
            mean_dist = np.mean(fg_dists)
            
            # Component recall
            num_cc, labels = cv2.connectedComponents(gt_bin)
            hit_cc = sum(1 for lbl in range(1, num_cc) if np.any(rend_foreground[labels == lbl]))
            cc_recall = (hit_cc / max(1, num_cc - 1)) * 100.0
            
            print(f"  Centerline raw 3x3 coverage: {coverage*100:.2f}%")
            print(f"  Foreground within stroke envelope (<=3.5px): {pct_within_3px:.2f}%, (<=6px): {pct_within_6px:.2f}%")
            print(f"  Component Recall: {hit_cc}/{num_cc-1} ({cc_recall:.2f}%), Mean distance: {mean_dist:.2f} px")
        else:
            iou = np.sum(intersection) / max(1, np.sum(union))
            dice = (2.0 * np.sum(intersection)) / max(1, (gt_count + np.sum(rend_foreground)))
            # Boundary precision: distance from vector outline to original stroke boundary
            dist_to_gt = cv2.distanceTransform((~gt_foreground).astype(np.uint8), cv2.DIST_L2, 5)
            rend_dists = dist_to_gt[rend_foreground]
            outline_match = np.mean(rend_dists <= 1.5) * 100.0
            print(f"  Outline IoU: {iou*100:.2f}%, Dice: {dice*100:.2f}%")
            print(f"  Outline Boundary Fidelity (<=1.5px from true boundary): {outline_match:.2f}%")

if __name__ == "__main__":
    for name, path in images.items():
        evaluate_image(name, path)
