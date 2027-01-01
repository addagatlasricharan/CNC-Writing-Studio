import cv2
import numpy as np
import re
import shutil
import logging
from pathlib import Path
from typing import List, Tuple, Optional

from app.models.document_schemas import (
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    ListElement,
    TableElement,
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

        self.last_diagram_bboxes: List[List[float]] = []

        if graphic_boxes and edge_pixel_count > 300:
            has_diagram = True
            # Cluster bounding boxes with vertical/horizontal gap thresholds to isolate distinct diagrams
            clusters: List[List[int]] = []
            for b in sorted(graphic_boxes, key=lambda bx: (bx[1], bx[0])):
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

            changed = True
            while changed and len(clusters) > 1:
                changed = False
                for i in range(len(clusters)):
                    for j in range(i + 1, len(clusters)):
                        ci, cj = clusters[i], clusters[j]
                        y_gap = max(0, cj[1] - ci[3], ci[1] - cj[3])
                        x_gap = max(0, cj[0] - ci[2], ci[0] - cj[2])
                        if y_gap <= 15 and x_gap <= 60:
                            ci[0] = min(ci[0], cj[0])
                            ci[1] = min(ci[1], cj[1])
                            ci[2] = max(ci[2], cj[2])
                            ci[3] = max(ci[3], cj[3])
                            clusters.pop(j)
                            changed = True
                            break
                    if changed:
                        break

            if clusters:
                clusters_sorted = sorted(clusters, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]), reverse=True)
                self.last_diagram_bboxes = [[float(v) for v in c] for c in clusters_sorted]
                diag_bbox = self.last_diagram_bboxes[0]
            else:
                min_x = float(min(b[0] for b in graphic_boxes))
                min_y = float(min(b[1] for b in graphic_boxes))
                max_x = float(max(b[2] for b in graphic_boxes))
                max_y = float(max(b[3] for b in graphic_boxes))
                diag_bbox = [min_x, min_y, max_x, max_y]
                self.last_diagram_bboxes = [diag_bbox]

        # 2. Photo / continuous-tone check (standard deviation of non-white pixels)
        non_white_mask = gray_non_text < 240
        non_white_ratio = float(np.sum(non_white_mask) / (h * w + 1e-5))
        is_photo = (non_white_ratio > 0.35 and edge_pixel_count < 1500)

        self.last_divider_lines = [] if is_photo else divider_lines
        self.last_card_borders = card_borders
        return has_diagram, diag_bbox, is_photo

    def _detect_tables_from_grid(
        self, img_bgr: np.ndarray, ocr_results: List[dict]
    ) -> List[Tuple[List[float], TableElement]]:
        """Detects grid-ruled tables using morphological H/V line intersections and maps OCR text into cells."""
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        h_len = max(25, w // 12)
        v_len = max(25, h // 12)
        h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
        v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
        grid = cv2.add(h_lines, v_lines)
        contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        def _cluster_positions(coords: np.ndarray, gap: int = 8) -> List[int]:
            if coords.size == 0:
                return []
            vals = sorted(int(v) for v in coords)
            groups: List[List[int]] = [[vals[0]]]
            for v in vals[1:]:
                if v - groups[-1][-1] <= gap:
                    groups[-1].append(v)
                else:
                    groups.append([v])
            return [int(round(sum(g) / len(g))) for g in groups]

        tables_out: List[Tuple[List[float], TableElement]] = []
        tbl_idx = 1
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < 120 or ch < 60:
                continue
            sub_h = h_lines[y:y + ch, x:x + cw]
            sub_v = v_lines[y:y + ch, x:x + cw]
            h_proj = np.where(np.sum(sub_h > 0, axis=1) >= cw * 0.55)[0]
            v_proj = np.where(np.sum(sub_v > 0, axis=0) >= ch * 0.55)[0]
            ys = _cluster_positions(h_proj)
            xs = _cluster_positions(v_proj)
            if len(ys) < 3 or len(xs) < 3:
                continue
            rows_n = len(ys) - 1
            cols_n = len(xs) - 1
            grid_txt = [["" for _ in range(cols_n)] for _ in range(rows_n)]
            hits = 0
            for item in ocr_results:
                tb = item["bbox"]
                cx = 0.5 * (tb[0] + tb[2]) - x
                cy = 0.5 * (tb[1] + tb[3]) - y
                if not (0 <= cx <= cw and 0 <= cy <= ch):
                    continue
                r_hit = next((r for r in range(rows_n) if ys[r] <= cy <= ys[r + 1]), None)
                c_hit = next((c for c in range(cols_n) if xs[c] <= cx <= xs[c + 1]), None)
                if r_hit is not None and c_hit is not None:
                    grid_txt[r_hit][c_hit] = (grid_txt[r_hit][c_hit] + " " + item["text"]).strip()
                    hits += 1
            non_empty = sum(1 for r in grid_txt for c in r if c)
            if non_empty < max(3, int(0.35 * rows_n * cols_n)) or hits < 2:
                continue
            bbox = [float(x), float(y), float(x + cw), float(y + ch)]
            tables_out.append((
                bbox,
                TableElement(
                    type="table",
                    table_id=f"IMG_TBL_{tbl_idx}",
                    headers=grid_txt[0],
                    rows=grid_txt[1:],
                    bbox=bbox,
                ),
            ))
            tbl_idx += 1
        return tables_out

    def parse(self, file_path: Path, assets_dir: Path) -> List[DocumentPage]:
        raw_bgr = OcrService.load_image_bgr(file_path)
        if raw_bgr is None or raw_bgr.size == 0:
            raise ValueError(f"Unable to read image file: {file_path.name}")

        # Deskew/contrast-normalize ONCE so OCR and graphic segmentation share one frame
        img_bgr, _ = OcrService.preprocess_image_with_meta(raw_bgr)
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
            from app.core.config import WORKSPACE_DIR
            rel_path = saved_path.relative_to(WORKSPACE_DIR).as_posix()
        except ValueError:
            try:
                rel_path = saved_path.relative_to(assets_dir.parent.parent.parent).as_posix()
            except ValueError:
                rel_path = saved_path.as_posix()

        # 2. Run OCR on the shared preprocessed frame (skip duplicate preprocess/deskew)
        ocr_results = OcrService.extract_text(img_bgr, skip_preprocess=True)
        text_bboxes = [r["bbox"] for r in ocr_results]

        # 2b. Detect ruled grid tables before diagram clustering so tables aren't misclassified as diagrams
        detected_tables = self._detect_tables_from_grid(img_bgr, ocr_results)
        table_bboxes = [tb for tb, _ in detected_tables]
        img_for_graphics = img_bgr.copy()
        for tb in table_bboxes:
            cv2.rectangle(
                img_for_graphics,
                (max(0, int(tb[0] - 4)), max(0, int(tb[1] - 4))),
                (min(w, int(tb[2] + 4)), min(h, int(tb[3] + 4))),
                (255, 255, 255),
                -1,
            )

        # 3. Detect non-text graphics (diagrams, shapes, photos) on the same frame
        has_diagram, diag_bbox, is_photo = self.detect_graphics(img_for_graphics, text_bboxes)
        diagram_bboxes = list(getattr(self, "last_diagram_bboxes", []) or ([diag_bbox] if diag_bbox else []))

        raw_elements: List[Tuple[float, float, DocumentElement]] = []
        for tb, tbl_elem in detected_tables:
            raw_elements.append((tb[1], tb[0], tbl_elem))

        # 4. Preserve ALL detected diagrams independently (DIAG_1, DIAG_2, ...)
        if has_diagram and diagram_bboxes:
            for d_idx, dbbox in enumerate(diagram_bboxes, start=1):
                dw_mm = round((dbbox[2] - dbbox[0]) * 0.264, 1)
                dh_mm = round((dbbox[3] - dbbox[1]) * 0.264, 1)

                v_strokes = None
                v_mode = None
                x0 = max(0, int(dbbox[0]))
                y0 = max(0, int(dbbox[1]))
                x1 = min(w, int(dbbox[2]))
                y1 = min(h, int(dbbox[3]))
                diag_crop = img_bgr[y0:y1, x0:x1]
                clean_rel_path = rel_path
                if diag_crop.size > 0:
                    try:
                        fname = "diagram_intact.png" if d_idx == 1 else f"diagram_intact_{d_idx}.png"
                        diag_file = assets_dir / fname
                        cv2.imwrite(str(diag_file), diag_crop)
                        try:
                            from app.core.config import WORKSPACE_DIR
                            clean_rel_path = diag_file.relative_to(WORKSPACE_DIR).as_posix()
                        except ValueError:
                            try:
                                clean_rel_path = diag_file.relative_to(assets_dir.parent.parent.parent).as_posix()
                            except ValueError:
                                clean_rel_path = diag_file.as_posix()

                        vectorizer = ImageVectorizer(VectorizationConfig(mode="centerline", dpi=96.0))
                        vec_res = vectorizer.vectorize(diag_crop)
                        offset_x_mm = round(x0 * 0.264, 3)
                        offset_y_mm = round(y0 * 0.264, 3)
                        v_strokes = [
                            [(round(p[0] + offset_x_mm, 3), round(p[1] + offset_y_mm, 3)) for p in st]
                            for st in vec_res.strokes
                        ]
                        v_mode = vec_res.mode
                    except Exception as ex:
                        logger.warning(f"Failed to vectorize diagram region {d_idx}: {ex}")
                        clean_rel_path = rel_path

                elem = DiagramElement(
                    type="diagram",
                    diagram_id=f"DIAG_{d_idx}",
                    file_path=clean_rel_path,
                    description=f"Technical Diagram / Graphic ({dw_mm} x {dh_mm} mm)",
                    width_mm=dw_mm,
                    height_mm=dh_mm,
                    bbox=dbbox,
                    vector_strokes=v_strokes,
                    vectorization_mode=v_mode,
                )
                raw_elements.append((dbbox[1], dbbox[0], elem))

        elif is_photo and not detected_tables:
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

        # 5. Populate text elements with OCR metadata (grouping bullet/numbered lists)
        first_text_emitted = False
        bullet_re = re.compile(r"^[\*\-\+•◦▪▫]\s+(.+)$")
        numbered_re = re.compile(r"^(\d{1,3})[\.\)]\s+(.+)$")
        pending_list_items: List[str] = []
        pending_list_type: Optional[str] = None
        pending_list_bbox: Optional[List[float]] = None
        pending_list_confs: List[float] = []

        def _flush_pending_list():
            nonlocal pending_list_items, pending_list_type, pending_list_bbox, pending_list_confs
            if pending_list_items and pending_list_type and pending_list_bbox:
                avg_conf = round(sum(pending_list_confs) / len(pending_list_confs), 3) if pending_list_confs else None
                raw_elements.append((
                    pending_list_bbox[1],
                    pending_list_bbox[0],
                    ListElement(
                        type="list",
                        list_type="bullet" if pending_list_type == "bullet" else "numbered",
                        items=list(pending_list_items),
                        bbox=list(pending_list_bbox),
                        ocr_confidence=avg_conf,
                        ocr_corrected=False,
                    ),
                ))
            pending_list_items = []
            pending_list_type = None
            pending_list_bbox = None
            pending_list_confs = []

        for item in ocr_results:
            text = item["text"]
            conf = item["confidence"]
            bbox = item["bbox"]

            # Suppress text already captured inside any detected diagram or ruled table
            in_table = any(
                (bbox[0] >= tb[0] - 8 and bbox[1] >= tb[1] - 8 and bbox[2] <= tb[2] + 8 and bbox[3] <= tb[3] + 8)
                for tb in table_bboxes
            )
            in_diagram = any(
                (bbox[0] >= db[0] - 10 and bbox[1] >= db[1] - 10 and bbox[2] <= db[2] + 10 and bbox[3] <= db[3] + 10)
                for db in diagram_bboxes
            )
            if in_table or in_diagram:
                continue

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

            bm = bullet_re.match(text)
            nm = numbered_re.match(text)
            is_decimal_h = bool(re.match(r"^\d+(?:\.\d+)+\s+\S+", text))
            is_upper_sec = bool(re.match(r"^\d+[\.\)]\s+[A-Z0-9\s\-_:]{3,60}$", text) and not text.endswith("."))

            if bm:
                first_text_emitted = True
                if pending_list_type != "bullet":
                    _flush_pending_list()
                    pending_list_type = "bullet"
                    pending_list_bbox = list(bbox)
                pending_list_items.append(bm.group(1).strip())
                pending_list_confs.append(conf)
                pending_list_bbox = [
                    min(pending_list_bbox[0], bbox[0]),
                    min(pending_list_bbox[1], bbox[1]),
                    max(pending_list_bbox[2], bbox[2]),
                    max(pending_list_bbox[3], bbox[3]),
                ]
                continue

            if nm and not is_upper_sec and not is_decimal_h and int(nm.group(1)) < 100:
                first_text_emitted = True
                if pending_list_type != "numbered":
                    _flush_pending_list()
                    pending_list_type = "numbered"
                    pending_list_bbox = list(bbox)
                pending_list_items.append(nm.group(2).strip())
                pending_list_confs.append(conf)
                pending_list_bbox = [
                    min(pending_list_bbox[0], bbox[0]),
                    min(pending_list_bbox[1], bbox[1]),
                    max(pending_list_bbox[2], bbox[2]),
                    max(pending_list_bbox[3], bbox[3]),
                ]
                continue

            _flush_pending_list()

            is_heading = (
                (not first_text_emitted and len(text) < 70 and not text.endswith("."))
                or (text.isupper() and 3 <= len(text) < 55 and not text.endswith((".", ",", ";")))
                or is_decimal_h
                or is_upper_sec
            )
            if is_heading:
                level = 1 if (not first_text_emitted and not is_decimal_h and not is_upper_sec) else (
                    min(6, text.split()[0].count(".") + 1) if is_decimal_h else 2
                )
                first_text_emitted = True
                elem = HeadingElement(
                    type="heading",
                    content=text,
                    level=level,
                    bbox=bbox,
                    ocr_confidence=conf,
                    ocr_corrected=False,
                )
            else:
                first_text_emitted = True
                elem = ParagraphElement(
                    type="paragraph",
                    content=text,
                    bbox=bbox,
                    ocr_confidence=conf,
                    ocr_corrected=False,
                )

            raw_elements.append((bbox[1], bbox[0], elem))

        _flush_pending_list()

        # Add horizontal divider lines / rules if detected
        divider_lines = getattr(self, "last_divider_lines", []) or []
        for dl_idx, dl in enumerate(divider_lines):
            dl_x0, dl_y0, dl_x1, dl_y1 = dl
            inside_region = any(
                (dl_x0 >= rb[0] - 10 and dl_y0 >= rb[1] - 10 and dl_x1 <= rb[2] + 10 and dl_y1 <= rb[3] + 10)
                for rb in (diagram_bboxes + table_bboxes)
            )
            if inside_region:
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
