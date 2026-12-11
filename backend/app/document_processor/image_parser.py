import cv2
import numpy as np
import shutil
import logging
from pathlib import Path
from typing import List, Tuple, Optional

from app.models.document_schemas import (
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    ListElement,
    ImageElement,
    DiagramElement,
    DocumentElement,
)
from app.document_processor.ocr_helper import OcrService
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig

logger = logging.getLogger(__name__)

class ImageParser:
    """
    Extracts readable text and diagrams/photographs from images using OpenCV and RapidOCR.
    Differentiates diagrams, photographs, and text regions to preserve graphic objects
    independently while extracting text with confidence scores and bounding boxes.
    """

    def __init__(self):
        pass

    def detect_graphics(
        self, img_bgr: np.ndarray, text_bboxes: List[List[float]]
    ) -> Tuple[bool, Optional[List[float]], bool]:
        """
        Detects non-text graphics (diagrams, shapes, photos) by masking out text regions.
        Returns: (has_diagram, diagram_bbox, is_photo)
        """
        h, w = img_bgr.shape[:2]
        img_non_text = img_bgr.copy()

        # Mask out recognized text regions with margin
        for tb in text_bboxes:
            x0 = max(0, int(tb[0] - 6))
            y0 = max(0, int(tb[1] - 6))
            x1 = min(w, int(tb[2] + 6))
            y1 = min(h, int(tb[3] + 6))
            cv2.rectangle(img_non_text, (x0, y0), (x1, y1), (255, 255, 255), -1)

        gray_non_text = cv2.cvtColor(img_non_text, cv2.COLOR_BGR2GRAY)

        # 1. Edge detection for line drawings, technical diagrams, flowcharts
        edges = cv2.Canny(gray_non_text, 50, 150)
        edge_pixel_count = int(np.sum(edges > 0))

        # Find tree contours of graphics (RETR_TREE ensures nested diagrams inside borders are extracted)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        graphic_boxes = []
        divider_lines = []
        card_borders = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            # Detect outer card/frame border (preserving rounded document border)
            if cw >= 0.75 * w and ch >= 0.75 * h:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.002 * peri, True)
                if 4 <= len(approx) <= 64:
                    card_borders.append(approx)
                continue
            # Filter out oversized half-page frames
            if (cw >= 0.90 * w and ch >= 0.50 * h) or (ch >= 0.90 * h and cw >= 0.50 * w):
                continue
            # Collect horizontal divider lines or rules
            if ch <= 8 and cw >= 0.20 * w:
                if not any(abs(y - dl[1]) <= 6 for dl in divider_lines):
                    divider_lines.append((x, y, x + cw, y + ch))
                continue
            # Filter out thin single divider lines or rules from diagram clustering
            if ch <= 6 or cw <= 6 or (cw > 20 and cw / max(1, ch) > 25) or (ch > 20 and ch / max(1, cw) > 25):
                continue
            # Filter out tiny noise and retain substantial graphic elements
            if cw > 25 and ch > 25 and (cw * ch) > 800:
                graphic_boxes.append((x, y, x + cw, y + ch))

        has_diagram = False
        diag_bbox: Optional[List[float]] = None

        if graphic_boxes and edge_pixel_count > 300:
            has_diagram = True
            # Cluster bounding boxes with vertical gap threshold to isolate primary diagram from lower tables/grids
            clusters = []
            for b in sorted(graphic_boxes, key=lambda bx: bx[1]):
                merged = False
                for c in clusters:
                    y_gap = max(0, b[1] - c[3], c[1] - b[3])
                    x_gap = max(0, b[0] - c[2], c[0] - b[2])
                    if y_gap <= 15 and x_gap <= 60:
                        c[0] = min(c[0], b[0])
                        c[1] = min(c[1], b[1])
                        c[2] = max(c[2], b[2])
                        c[3] = max(c[3], b[3])
                        merged = True
                        break
                if not merged:
                    clusters.append(list(b))

            if clusters:
                primary_cluster = max(clusters, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
                diag_bbox = [float(primary_cluster[0]), float(primary_cluster[1]), float(primary_cluster[2]), float(primary_cluster[3])]
            else:
                min_x = float(min(b[0] for b in graphic_boxes))
                min_y = float(min(b[1] for b in graphic_boxes))
                max_x = float(max(b[2] for b in graphic_boxes))
                max_y = float(max(b[3] for b in graphic_boxes))
                diag_bbox = [min_x, min_y, max_x, max_y]

        # 2. Photo / continuous-tone check (standard deviation of non-white pixels)
        non_white_mask = gray_non_text < 240
        non_white_ratio = float(np.sum(non_white_mask) / (h * w + 1e-5))
        is_photo = (non_white_ratio > 0.35 and edge_pixel_count < 1500)

        self.last_divider_lines = divider_lines
        self.last_card_borders = card_borders
        return has_diagram, diag_bbox, is_photo

    def parse(self, file_path: Path, assets_dir: Path) -> List[DocumentPage]:
        img_bgr = cv2.imread(str(file_path))
        if img_bgr is None:
            raise ValueError(f"Unable to read image file: {file_path.name}")

        h, w = img_bgr.shape[:2]
        # Standard mm conversion assuming 96 DPI default (0.264583 mm/px)
        width_mm = round(w * 0.264, 1)
        height_mm = round(h * 0.264, 1)

        # 1. Copy original image asset
        assets_dir.mkdir(parents=True, exist_ok=True)
        saved_img_name = f"image_src{file_path.suffix}"
        saved_path = assets_dir / saved_img_name
        shutil.copy2(file_path, saved_path)
        try:
            rel_path = str(saved_path.relative_to(assets_dir.parent.parent.parent))
        except ValueError:
            rel_path = str(saved_path)

        # 2. Run OCR to extract text lines, bounding boxes, and confidence scores
        ocr_results = OcrService.extract_text(img_bgr)
        text_bboxes = [r["bbox"] for r in ocr_results]

        # 3. Detect non-text graphics (diagrams, photos, shapes)
        has_diagram, diag_bbox, is_photo = self.detect_graphics(img_bgr, text_bboxes)

        raw_elements: List[Tuple[float, float, DocumentElement]] = []

        # 4. If diagram or photo detected, preserve as independent graphic element
        if has_diagram:
            dbbox = diag_bbox or [0.0, 0.0, float(w), float(h)]
            dw_mm = round((dbbox[2] - dbbox[0]) * 0.264, 1)
            dh_mm = round((dbbox[3] - dbbox[1]) * 0.264, 1)

            # Crop diagram region and vectorize into physical stroke paths
            v_strokes = None
            v_mode = None
            x0 = max(0, int(dbbox[0]))
            y0 = max(0, int(dbbox[1]))
            x1 = min(w, int(dbbox[2]))
            y1 = min(h, int(dbbox[3]))
            diag_crop = img_bgr[y0:y1, x0:x1]
            if diag_crop.size > 0:
                try:
                    # Preserve diagram intact with all internal labels and arrows in exact alignment
                    diag_file = assets_dir / "diagram_intact.png"
                    cv2.imwrite(str(diag_file), diag_crop)
                    try:
                        clean_rel_path = str(diag_file.relative_to(assets_dir.parent.parent.parent))
                    except ValueError:
                        clean_rel_path = str(diag_file)

                    vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
                    vec_res = vectorizer.vectorize(diag_crop)
                    # Translate strokes by crop offset so strokes match absolute page coordinates
                    offset_x_mm = round(x0 * 0.264, 3)
                    offset_y_mm = round(y0 * 0.264, 3)
                    translated_strokes = []
                    for st in vec_res.strokes:
                        translated_strokes.append([(round(p[0] + offset_x_mm, 3), round(p[1] + offset_y_mm, 3)) for p in st])
                    v_strokes = translated_strokes
                    v_mode = vec_res.mode
                except Exception as ex:
                    logger.warning(f"Failed to vectorize diagram region: {ex}")
                    clean_rel_path = rel_path

            elem = DiagramElement(
                type="diagram",
                diagram_id="DIAG_1",
                file_path=clean_rel_path if 'clean_rel_path' in locals() else rel_path,
                description=f"Technical Diagram / Graphic ({dw_mm} x {dh_mm} mm)",
                width_mm=dw_mm,
                height_mm=dh_mm,
                bbox=dbbox,
                vector_strokes=v_strokes,
                vectorization_mode=v_mode,
            )
            raw_elements.append((dbbox[1], dbbox[0], elem))

        elif is_photo:
            elem = ImageElement(
                type="image",
                image_id="IMG_1",
                file_path=rel_path,
                width_mm=width_mm,
                height_mm=height_mm,
                is_diagram=False,
                caption=f"Embedded Photograph ({w}x{h} px)",
                bbox=[0.0, 0.0, float(w), float(h)],
            )
            raw_elements.append((0.0, 0.0, elem))

        # Extract small bullet dots from non-text image regions to reconstruct list markers
        bullet_dots: List[Tuple[int, int, int, int]] = []
        try:
            gray_for_dots = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            edges_for_dots = cv2.Canny(gray_for_dots, 50, 150)
            dot_contours, _ = cv2.findContours(edges_for_dots, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for dc in dot_contours:
                dx, dy, dcw, dch = cv2.boundingRect(dc)
                if 5 <= dcw <= 20 and 5 <= dch <= 20 and 0.5 <= (dcw / dch) <= 2.0:
                    bullet_dots.append((dx, dy, dcw, dch))
        except Exception as e:
            logger.debug(f"Bullet dot extraction skipped: {e}")

        # 5. Populate text elements with OCR metadata
        for idx, item in enumerate(ocr_results):
            text = item["text"]
            conf = item["confidence"]
            bbox = item["bbox"]

            # If text is inside diagram, suppress independent text element (it is already in diagram vector strokes)
            if has_diagram and diag_bbox:
                tb = bbox
                if (tb[0] >= diag_bbox[0] - 10 and tb[1] >= diag_bbox[1] - 10 and
                    tb[2] <= diag_bbox[2] + 10 and tb[3] <= diag_bbox[3] + 10):
                    continue

            # Heading heuristic: first text line if short, or uppercase short text, or numbered heading
            is_heading = (idx == 0 and len(text) < 70) or (text.isupper() and len(text) < 50) or any(text.startswith(f"{n}.") for n in range(1, 10))
            if is_heading:
                level = 1 if idx == 0 else 2
                elem = HeadingElement(
                    type="heading",
                    content=text,
                    level=level,
                    bbox=bbox,
                    ocr_confidence=conf,
                    ocr_corrected=False,
                )
            else:
                # Check for preceding bullet dot immediately to the left
                ty_mid = (bbox[1] + bbox[3]) / 2.0
                matching_dot = None
                for b_dot in bullet_dots:
                    if b_dot[0] < bbox[0] and (bbox[0] - b_dot[0]) <= 45 and abs((b_dot[1] + b_dot[3] / 2.0) - ty_mid) <= 15:
                        matching_dot = b_dot
                        break

                if matching_dot and not text.startswith(("•", "-", "*")):
                    text = f"• {text}"
                    bbox = [float(matching_dot[0]), bbox[1], bbox[2], bbox[3]]

                elem = ParagraphElement(
                    type="paragraph",
                    content=text,
                    bbox=bbox,
                    ocr_confidence=conf,
                    ocr_corrected=False,
                )

            raw_elements.append((bbox[1], bbox[0], elem))

        # Add horizontal divider lines / rules if detected
        divider_lines = getattr(self, "last_divider_lines", []) or []
        for dl_idx, dl in enumerate(divider_lines):
            dl_x0, dl_y0, dl_x1, dl_y1 = dl
            if has_diagram and diag_bbox:
                if (dl_x0 >= diag_bbox[0] - 10 and dl_y0 >= diag_bbox[1] - 10 and
                    dl_x1 <= diag_bbox[2] + 10 and dl_y1 <= diag_bbox[3] + 10):
                    continue
            rule_elem = DiagramElement(
                type="diagram",
                diagram_id=f"RULE_{dl_idx+1}",
                file_path="",
                description="Horizontal Divider Rule",
                width_mm=round((dl_x1 - dl_x0) * 0.264, 1),
                height_mm=1.0,
                bbox=[float(dl_x0), float(dl_y0), float(dl_x1), float(dl_y1)],
                vector_strokes=[[(round(dl_x0 * 0.264, 3), round(dl_y0 * 0.264, 3)), (round(dl_x1 * 0.264, 3), round(dl_y0 * 0.264, 3))]],
                vectorization_mode="centerline",
            )
            raw_elements.append((float(dl_y0), float(dl_x0), rule_elem))

        # Add outer card frame / border if detected
        card_borders = getattr(self, "last_card_borders", []) or []
        if card_borders:
            best_cb = max(card_borders, key=lambda cnt: cv2.boundingRect(cnt)[2] * cv2.boundingRect(cnt)[3])
            bx, by, bcw, bch = cv2.boundingRect(best_cb)
            cb_pts = [(round(p[0][0] * 0.264, 3), round(p[0][1] * 0.264, 3)) for p in best_cb]
            if len(cb_pts) >= 4:
                cb_pts.append(cb_pts[0])
                card_elem = DiagramElement(
                    type="diagram",
                    diagram_id="CARD_BORDER",
                    file_path="",
                    description="Page Frame / Card Border",
                    width_mm=round(bcw * 0.264, 1),
                    height_mm=round(bch * 0.264, 1),
                    bbox=[float(bx), float(by), float(bx + bcw), float(by + bch)],
                    vector_strokes=[cb_pts],
                    vectorization_mode="centerline",
                )
                raw_elements.append((0.0, 0.0, card_elem))

        # If absolutely no text and no diagram were detected, preserve the whole image as an ImageElement
        if not raw_elements:
            elem = ImageElement(
                type="image",
                image_id="IMG_SRC",
                file_path=rel_path,
                width_mm=width_mm,
                height_mm=height_mm,
                is_diagram=False,
                caption=f"Image Asset ({w}x{h} px)",
                bbox=[0.0, 0.0, float(w), float(h)],
            )
            raw_elements.append((0.0, 0.0, elem))

        # Sort all elements by vertical position y0, then horizontal x0
        ordered_elements = [item[2] for item in sorted(raw_elements, key=lambda x: (x[0], x[1]))]

        total_chars = sum(len(r["text"]) for r in ocr_results)
        text_density = min(1.0, round(total_chars / 300.0, 2))

        page = DocumentPage(
            page_number=1,
            width_pt=w * 0.75,
            height_pt=h * 0.75,
            width_mm=width_mm,
            height_mm=height_mm,
            elements=ordered_elements,
            has_scanned_content=True,
            text_density=text_density,
        )

        return [page]
