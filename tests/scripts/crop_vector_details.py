import cv2
import numpy as np
from pathlib import Path

eval_dir = Path("scratch/vector_eval")
crop_dir = Path("scratch/vector_eval/crops")
crop_dir.mkdir(parents=True, exist_ok=True)

# Regions of interest: (ymin_ratio, xmin_ratio, ymax_ratio, xmax_ratio, label)
rois = {
    "doc_card": [
        (0.04, 0.04, 0.16, 0.65, "title_header"),
        (0.52, 0.05, 0.64, 0.55, "bullet_list"),
        (0.70, 0.06, 0.88, 0.94, "workflow_boxes"),
    ],
    "gear_mech": [
        (0.12, 0.20, 0.52, 0.82, "gears_mesh"),
        (0.55, 0.58, 0.72, 0.96, "nand_gate"),
        (0.78, 0.24, 0.95, 0.78, "math_equation"),
        (0.52, 0.03, 0.77, 0.52, "param_table"),
    ],
    "isometric_cad": [
        (0.05, 0.32, 0.45, 0.68, "central_cylinders"),
        (0.42, 0.10, 0.65, 0.35, "cubes_and_cross"),
        (0.68, 0.50, 0.92, 0.72, "lower_plate_circ"),
    ],
    "flowchart": [
        (0.22, 0.26, 0.44, 0.48, "decision_diamond"),
        (0.13, 0.36, 0.21, 0.62, "top_box"),
        (0.46, 0.60, 0.55, 0.84, "create_mask_arrow"),
    ],
}

orig_images = {
    "doc_card": Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1793636718745_10609148.png"),
    "gear_mech": Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1793636718989_7e049db2.jpg"),
    "isometric_cad": Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1793636718931_3cca58ea.jpg"),
    "flowchart": Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1793636718931_1c1c3f83.jpg"),
}

def create_comparison_grid(name, orig_img, outline_img, centerline_img, roi, label):
    h, w = orig_img.shape[:2]
    y1, x1, y2, x2 = int(roi[0]*h), int(roi[1]*w), int(roi[2]*h), int(roi[3]*w)
    
    crop_orig = orig_img[y1:y2, x1:x2]
    crop_out = outline_img[y1:y2, x1:x2]
    crop_cent = centerline_img[y1:y2, x1:x2]
    
    # Ensure all are 3-channel
    if len(crop_orig.shape) == 2:
        crop_orig = cv2.cvtColor(crop_orig, cv2.COLOR_GRAY2BGR)
    if len(crop_out.shape) == 2:
        crop_out = cv2.cvtColor(crop_out, cv2.COLOR_GRAY2BGR)
    if len(crop_cent.shape) == 2:
        crop_cent = cv2.cvtColor(crop_cent, cv2.COLOR_GRAY2BGR)
        
    # Scale up by 2x for deep inspection
    scale = 2
    ch, cw = crop_orig.shape[:2]
    crop_orig_lg = cv2.resize(crop_orig, (cw*scale, ch*scale), interpolation=cv2.INTER_NEAREST)
    crop_out_lg = cv2.resize(crop_out, (cw*scale, ch*scale), interpolation=cv2.INTER_NEAREST)
    crop_cent_lg = cv2.resize(crop_cent, (cw*scale, ch*scale), interpolation=cv2.INTER_NEAREST)
    
    # Add title labels
    def add_label(img, text):
        header = np.full((32, img.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(header, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
        return np.vstack([header, img])
        
    p1 = add_label(crop_orig_lg, "1. ORIGINAL CROP")
    p2 = add_label(crop_out_lg, "2. OUTLINE VECTOR")
    p3 = add_label(crop_cent_lg, "3. CENTERLINE VECTOR")
    
    # Separator
    sep = np.full((p1.shape[0], 4, 3), 200, dtype=np.uint8)
    combined = np.hstack([p1, sep, p2, sep, p3])
    
    out_path = crop_dir / f"{name}_{label}_comparison.png"
    cv2.imwrite(str(out_path), combined)
    print(f"Generated comparison crop: {out_path.name}")

def main():
    for name, orig_path in orig_images.items():
        orig = cv2.imread(str(orig_path))
        out_render = cv2.imread(str(eval_dir / f"{name}_outline_render.png"))
        cent_render = cv2.imread(str(eval_dir / f"{name}_centerline_render.png"))
        
        if orig is None or out_render is None or cent_render is None:
            print(f"Skipping {name}, files not ready yet.")
            continue
            
        for roi_spec in rois.get(name, []):
            roi = roi_spec[:4]
            label = roi_spec[4]
            create_comparison_grid(name, orig, out_render, cent_render, roi, label)

if __name__ == "__main__":
    main()

