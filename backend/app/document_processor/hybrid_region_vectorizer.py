import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Literal

import cv2
import numpy as np
import pymupdf

from app.core.config import STORAGE_DIR
from app.document_processor.intermediate_store import IntermediateStore
from app.document_processor.pdf_vector_utils import PT_TO_MM
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
from app.models.document_schemas import DocumentPage

logger = logging.getLogger(__name__)

# Bounded LRU-style cache for vectorized PDF crop regions so re-plotting margins,
# page switches, or G-code preview regenerations remain instantaneous.
_HYBRID_CROP_CACHE: Dict[Tuple[Any, ...], Tuple[List[List[Tuple[float, float]]], int, int]] = {}
_HYBRID_CROP_CACHE_MAX = 128


@dataclass
class HybridCropRegion:
    """Represents a unified PDF graphic region (points) selected for cropped ImageVectorizer processing."""
    rect_pt: Tuple[float, float, float, float]        # Padded clip rectangle in PDF points
    core_rect_pt: Tuple[float, float, float, float]   # Unpadded union bbox of original graphic elements
    kind: Literal["diagram", "image", "mixed"]
    source_ids: List[str] = field(default_factory=list)
    inside_table: bool = False


@dataclass
class HybridCropPlan:
    """
    Output of the plug-and-play Hybrid Crop Image Vectorizer stage for one PDF page.
    All converted strokes are already mapped into the page's A4/target millimeter frame.
    """
    enabled: bool = False
    regions: List[HybridCropRegion] = field(default_factory=list)
    strokes_mm: List[List[Tuple[float, float]]] = field(default_factory=list)
    suppressed_elem_ids: Set[int] = field(default_factory=set)   # id(elem) of replaced diagrams/images/text
    suppressed_rects_pt: List[Tuple[float, float, float, float]] = field(default_factory=list)
    core_rects_pt: List[Tuple[float, float, float, float]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def should_skip_element(self, elem: Any, elem_type: str) -> bool:
        """Returns True if an element has already been absorbed into a hybrid cropped region."""
        if not self.enabled:
            return False
        if id(elem) in self.suppressed_elem_ids:
            return True
        return False

    def filter_positioned_lines(self, lines: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
        """
        Filters out individual PositionedLine records that sit inside any cropped hybrid diagram/image
        so embedded diagram labels are not double-drawn on top of ImageVectorizer strokes,
        while preserving surrounding prose lines in the same block.
        """
        if not self.enabled or not lines or not self.suppressed_rects_pt:
            return lines

        kept: List[Any] = []
        for ln in lines:
            bbox = ln.get("bbox") if isinstance(ln, dict) else getattr(ln, "bbox", None)
            if not bbox or len(bbox) != 4:
                kept.append(ln)
                continue
            lx0, ly0, lx1, ly1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            if lx1 <= lx0 or ly1 <= ly0:
                kept.append(ln)
                continue

            cx = 0.5 * (lx0 + lx1)
            cy = 0.5 * (ly0 + ly1)
            line_area = max(1.0, (lx1 - lx0) * (ly1 - ly0))

            suppressed = False
            for idx, (rx0, ry0, rx1, ry1) in enumerate(self.suppressed_rects_pt):
                ux0, uy0, ux1, uy1 = self.core_rects_pt[idx]
                # Center strictly inside core unpadded graphic or strong overlap with clip rect
                if (ux0 - 1.5) <= cx <= (ux1 + 1.5) and (uy0 - 1.5) <= cy <= (uy1 + 1.5):
                    suppressed = True
                    break
                ix0 = max(lx0, rx0)
                iy0 = max(ly0, ry0)
                ix1 = min(lx1, rx1)
                iy1 = min(ly1, ry1)
                if ix1 > ix0 and iy1 > iy0:
                    overlap_ratio = ((ix1 - ix0) * (iy1 - iy0)) / line_area
                    if overlap_ratio >= 0.55:
                        suppressed = True
                        break

            if not suppressed:
                kept.append(ln)
        return kept


def _overlap_ratio(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def _merge_boxes(
    candidates: List[Dict[str, Any]],
    merge_gap_pt: float = 8.0,
) -> List[Dict[str, Any]]:
    """
    Clusters overlapping or tightly adjacent diagram/image boxes so multi-part figures
    (e.g. ER boxes + relationship diamond + connecting lines) render in one unified crop,
    while never coalescing across separate stacked sections (> merge_gap_pt apart).
    """
    if len(candidates) <= 1:
        return candidates

    merged = [dict(c) for c in candidates]
    changed = True
    while changed:
        changed = False
        out: List[Dict[str, Any]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = dict(merged[i])
            cur_elems = list(cur["elem_refs"])
            cur_ids = list(cur["source_ids"])
            cur_kind = cur["kind"]
            cur_in_tbl = bool(cur["inside_table"])
            ax0, ay0, ax1, ay1 = cur["bbox_pt"]

            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                # Avoid cross-merging tiny individual table-cell icons with outer regions
                if cur_in_tbl != bool(merged[j]["inside_table"]):
                    continue
                bx0, by0, bx1, by1 = merged[j]["bbox_pt"]
                if (
                    (ax0 - merge_gap_pt) <= bx1
                    and (bx0 - merge_gap_pt) <= ax1
                    and (ay0 - merge_gap_pt) <= by1
                    and (by0 - merge_gap_pt) <= ay1
                ):
                    ax0 = min(ax0, bx0)
                    ay0 = min(ay0, by0)
                    ax1 = max(ax1, bx1)
                    ay1 = max(ay1, by1)
                    cur_elems.extend(merged[j]["elem_refs"])
                    cur_ids.extend(merged[j]["source_ids"])
                    if cur_kind != merged[j]["kind"]:
                        cur_kind = "mixed"
                    cur_in_tbl = cur_in_tbl or bool(merged[j]["inside_table"])
                    used[j] = True
                    changed = True

            cur["bbox_pt"] = (ax0, ay0, ax1, ay1)
            cur["elem_refs"] = cur_elems
            cur["source_ids"] = cur_ids
            cur["kind"] = cur_kind
            cur["inside_table"] = cur_in_tbl
            out.append(cur)
        merged = out
    return merged


class HybridRegionVectorizer:
    """
    Plug-and-play Hybrid DocEngine-to-Plotter processor.

    Detects ONLY the specific bounding areas of diagrams, charts, plots, flowcharts, and
    embedded figures on a PDF page, renders tight high-DPI crops via PyMuPDF, runs
    ImageVectorizer exclusively on those cropped regions, and maps resulting strokes into
    the exact A4/target millimeter frame while leaving body prose, headings, code, formulas,
    frames, and structured tables on the ultra-fast native Hershey/vector pipeline.
    """

    def __init__(self, store: Optional[IntermediateStore] = None):
        self.store = store or IntermediateStore()

    @staticmethod
    def _is_candidate_graphic(
        elem: Any,
        e_type: str,
        page_w_pt: float,
        page_h_pt: float,
    ) -> bool:
        bbox = getattr(elem, "bbox", None)
        if not bbox or len(bbox) != 4:
            return False
        x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if x1 <= x0 or y1 <= y0:
            return False

        w_pt = x1 - x0
        h_pt = y1 - y0
        w_mm = w_pt * PT_TO_MM
        h_mm = h_pt * PT_TO_MM
        page_area = max(1.0, page_w_pt * page_h_pt)
        area_ratio = (w_pt * h_pt) / page_area

        if e_type == "image":
            if getattr(elem, "is_inline_symbol", False):
                return False
            # Never turn an entire full-page scan background into a hybrid crop
            if area_ratio > 0.80:
                return False
            if w_mm < 6.0 and h_mm < 6.0:
                return False
            return True

        if e_type == "diagram":
            diag_id = str(getattr(elem, "diagram_id", "") or "")
            # Always keep outer page border frame on crisp native single-line vectors
            if diag_id.startswith("VEC_FRAME_"):
                return False
            # Also exclude unlabeled outer page border frames spanning almost the full sheet
            if (w_pt >= 0.78 * page_w_pt and h_pt >= 0.70 * page_h_pt) or area_ratio > 0.65:
                return False
            # Keep 1D underlines, horizontal/vertical dividers, equation fraction bars, and matrix brackets native
            if w_mm < 6.5 or h_mm < 4.5:
                return False
            return True

        return False

    @staticmethod
    def _is_ruled_prose_table(
        elem_bbox_pt: Tuple[float, float, float, float],
        clean_elements: List[Any],
        page_w_pt: float,
    ) -> bool:
        """
        Detects ruled multi-row tables emitted as a single composite DiagramElement
        (e.g. notation/definition tables with >=6 multi-character prose entries across rows)
        so they remain on the fast native vector+Hershey path instead of turning table prose into bitmap.
        """
        w_pt = elem_bbox_pt[2] - elem_bbox_pt[0]
        if w_pt < 0.65 * page_w_pt:
            return False

        row_y_buckets: Set[int] = set()
        prose_hits = 0
        for other in clean_elements:
            otype = getattr(other, "type", "")
            if otype not in ("paragraph", "heading", "list"):
                continue
            ob = getattr(other, "bbox", None)
            if not ob or len(ob) != 4:
                continue
            ob_pt = (float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3]))
            if _overlap_ratio(ob_pt, elem_bbox_pt) < 0.65:
                continue
            txt = str(getattr(other, "content", "") or "").strip()
            if len(txt) >= 10:
                prose_hits += 1
                row_y_buckets.add(int(round(0.5 * (ob_pt[1] + ob_pt[3]) / 12.0)))

            for ln in (getattr(other, "positioned_lines", None) or []):
                lb = ln.get("bbox") if isinstance(ln, dict) else getattr(ln, "bbox", None)
                lt = (ln.get("text") if isinstance(ln, dict) else getattr(ln, "text", "")) or ""
                if lb and len(lb) == 4 and len(lt.strip()) >= 10:
                    lb_pt = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))
                    if _overlap_ratio(lb_pt, elem_bbox_pt) >= 0.65:
                        row_y_buckets.add(int(round(0.5 * (lb_pt[1] + lb_pt[3]) / 12.0)))
                        prose_hits += 1

        return len(row_y_buckets) >= 5 and prose_hits >= 6

    @staticmethod
    def _resolve_raw_image_asset(doc_id: str, file_path_str: str) -> Optional[Path]:
        if not file_path_str:
            return None
        p = Path(file_path_str)
        if p.is_absolute() and p.exists():
            return p
        c1 = Path(file_path_str)
        if c1.exists():
            return c1
        c2 = STORAGE_DIR / "documents" / doc_id / "assets" / p.name
        if c2.exists():
            return c2
        c3 = STORAGE_DIR / file_path_str
        if c3.exists():
            return c3
        return None

    @staticmethod
    def _choose_crop_dpi(clip_w_pt: float, clip_h_pt: float) -> int:
        max_pt = max(clip_w_pt, clip_h_pt, 1.0)
        # Keep longest side ~680-760 px for charts/wide diagrams (fast + crisp even under 2x/3x supersampling),
        # and sharp up to 220 DPI on small vector diagrams so compact labels stay distinct.
        dpi = (1450.0 * 72.0) / max(36.0, max_pt)
        return int(round(max(240.0, min(380.0, dpi))))

    @staticmethod
    def _choose_region_vector_mode(
        kind: Literal["diagram", "image", "mixed"],
        img_bgr: np.ndarray,
        diagram_vector_mode: Literal["centerline", "outline"],
        image_vector_mode: Literal["centerline", "outline"],
    ) -> Literal["centerline", "outline"]:
        if kind in ("diagram", "mixed"):
            return diagram_vector_mode
        # For embedded chart/plot/flowchart images on clean bright canvas (> 60% bright white pixels),
        # follow diagram_vector_mode (typically single-stroke centerline) so axes, curves, and chart
        # text do not bloat into double-walled outline ribbons unless outline was explicitly selected.
        if diagram_vector_mode == image_vector_mode:
            return diagram_vector_mode
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        bright_ratio = float(np.mean(gray > 210))
        if bright_ratio >= 0.60:
            return diagram_vector_mode
        return image_vector_mode

    def _vectorize_bgr_crop(
        self,
        cache_key: Tuple[Any, ...],
        img_bgr: np.ndarray,
        eff_dpi: float,
        kind: Literal["diagram", "image", "mixed"],
        diagram_vector_mode: Literal["centerline", "outline"],
        image_vector_mode: Literal["centerline", "outline"],
    ) -> Tuple[List[List[Tuple[float, float]]], int, int]:
        h_px, w_px = img_bgr.shape[:2]
        if w_px < 4 or h_px < 4:
            return [], w_px, h_px

        vec_mode = self._choose_region_vector_mode(kind, img_bgr, diagram_vector_mode, image_vector_mode)

        is_img_like = (kind == "image")
        vec_cfg = VectorizationConfig(
            mode=vec_mode,
            quality="extra_high",
            dpi=float(eff_dpi),
            threshold_method="otsu",
            min_component_area_px=1 if not is_img_like else 2,
            max_spur_length_mm=0.18 if is_img_like else 0.14,
            rdp_epsilon_mm=0.025 if is_img_like else 0.02,
            thinning_algorithm="zhang_suen",
            adaptive_infill=False,
            curve_fit_mode="bezier",
            bezier_epsilon_mm=0.03 if is_img_like else 0.025,
            curve_smoothness=0.42 if is_img_like else 0.36,
            snap_primitives=True,
            subpixel_refine=True,
            optimize_travel=True,
            fit_mode="fit",
            bed_width_mm=2000.0,
            bed_height_mm=2000.0,
            target_layout=None,
        )
        res = ImageVectorizer(vec_cfg).vectorize(img_bgr, config=vec_cfg)

        # In VectorizationConfig without target_layout (bed 2000x2000 > crop size -> scale=1.0),
        # physical mm range of the rendered image is source_width_mm x source_height_mm.
        phys_w_mm = max(1e-6, w_px * (25.4 / float(eff_dpi)))
        phys_h_mm = max(1e-6, h_px * (25.4 / float(eff_dpi)))

        norm_strokes: List[List[Tuple[float, float]]] = []
        for st in res.strokes:
            if len(st) < 2:
                continue
            nst = [
                (
                    min(1.0, max(0.0, p[0] / phys_w_mm)),
                    min(1.0, max(0.0, p[1] / phys_h_mm)),
                )
                for p in st
            ]
            norm_strokes.append(nst)

        entry = (norm_strokes, w_px, h_px)
        if len(_HYBRID_CROP_CACHE) >= _HYBRID_CROP_CACHE_MAX:
            _HYBRID_CROP_CACHE.pop(next(iter(_HYBRID_CROP_CACHE)))
        _HYBRID_CROP_CACHE[cache_key] = entry
        return entry

    def _vectorize_pdf_clip(
        self,
        pdf_path: Path,
        pdf_mtime: float,
        fitz_page: pymupdf.Page,
        page_num_1based: int,
        clip_rect: pymupdf.Rect,
        crop_dpi: int,
        kind: Literal["diagram", "image", "mixed"],
        diagram_vector_mode: Literal["centerline", "outline"],
        image_vector_mode: Literal["centerline", "outline"],
    ) -> Tuple[List[List[Tuple[float, float]]], int, int]:
        """
        Renders `clip_rect` from the PDF page at `crop_dpi` into BGR, runs ImageVectorizer,
        and returns `(normalized_unit_strokes_0_to_1, w_px, h_px)`.
        Normalized `[0..1]` unit coordinates decouple exact bitmap resolution from A4 sheet mapping.
        """
        r_key = (
            round(clip_rect.x0, 2),
            round(clip_rect.y0, 2),
            round(clip_rect.x1, 2),
            round(clip_rect.y1, 2),
        )
        cache_key = (
            str(pdf_path),
            pdf_mtime,
            page_num_1based,
            r_key,
            crop_dpi,
            kind,
            diagram_vector_mode,
            image_vector_mode,
        )
        cached = _HYBRID_CROP_CACHE.get(cache_key)
        if cached is not None:
            return cached

        pix = fitz_page.get_pixmap(clip=clip_rect, dpi=crop_dpi, alpha=False)
        w_px, h_px = pix.width, pix.height
        if w_px < 4 or h_px < 4:
            return [], w_px, h_px

        arr_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h_px, w_px, pix.n)
        if pix.n == 3:
            img_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
        elif pix.n == 4:
            img_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGBA2BGR)
        else:
            img_bgr = cv2.cvtColor(arr_rgb[:, :, 0], cv2.COLOR_GRAY2BGR)

        return self._vectorize_bgr_crop(
            cache_key=cache_key,
            img_bgr=img_bgr,
            eff_dpi=float(crop_dpi),
            kind=kind,
            diagram_vector_mode=diagram_vector_mode,
            image_vector_mode=image_vector_mode,
        )

    def prepare_plan(
        self,
        page: DocumentPage,
        doc_id: str,
        source_type: str,
        clean_elements: List[Any],
        global_scale: float,
        offset_x: float,
        offset_y: float,
        diagram_vector_mode: Literal["centerline", "outline"] = "centerline",
        image_vector_mode: Literal["centerline", "outline"] = "outline",
        pdf_path_override: Optional[Path] = None,
    ) -> HybridCropPlan:
        """
        Scans `clean_elements` for eligible diagram/chart/image bounding boxes on a PDF page,
        renders tight PDF crops for ONLY those regions, runs ImageVectorizer, maps strokes into
        A4 sheet millimeters, and identifies overlapping standalone text labels to suppress.
        """
        t0 = time.perf_counter()
        if source_type != "pdf" or getattr(page, "has_scanned_content", False):
            return HybridCropPlan(enabled=False, metrics={"reason": "non_digital_pdf"})

        raw_pdf = pdf_path_override or self.store.get_raw_file_path(doc_id)
        if not raw_pdf or not raw_pdf.exists() or raw_pdf.suffix.lower() != ".pdf":
            return HybridCropPlan(enabled=False, metrics={"reason": "raw_pdf_unavailable"})

        page_w_pt = float(getattr(page, "width_mm", 210.0) or 210.0) / PT_TO_MM
        page_h_pt = float(getattr(page, "height_mm", 297.0) or 297.0) / PT_TO_MM

        table_bboxes_pt: List[Tuple[float, float, float, float]] = []
        for el in clean_elements:
            if getattr(el, "type", "") == "table":
                tb = getattr(el, "bbox", None)
                if tb and len(tb) == 4:
                    table_bboxes_pt.append((float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3])))

        candidates: List[Dict[str, Any]] = []
        for el in clean_elements:
            e_type = getattr(el, "type", "")
            if not self._is_candidate_graphic(el, e_type, page_w_pt, page_h_pt):
                continue
            bx0, by0, bx1, by1 = [float(v) for v in el.bbox]
            src_id = str(getattr(el, "diagram_id", getattr(el, "image_id", "gfx")))
            in_tbl = any(_overlap_ratio((bx0, by0, bx1, by1), tb) >= 0.60 for tb in table_bboxes_pt)
            # Clean geometric primitives strictly inside structured tables (e.g. ER notation tables)
            # already plot faster and sharper natively alongside their cell grid lines.
            if (in_tbl and e_type == "diagram") or (
                e_type == "diagram" and self._is_ruled_prose_table((bx0, by0, bx1, by1), clean_elements, page_w_pt)
            ):
                continue
            candidates.append(
                {
                    "bbox_pt": (bx0, by0, bx1, by1),
                    "elem_refs": [el],
                    "source_ids": [src_id],
                    "kind": "diagram" if e_type == "diagram" else "image",
                    "inside_table": in_tbl,
                }
            )

        if not candidates:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return HybridCropPlan(
                enabled=True,
                regions=[],
                strokes_mm=[],
                metrics={
                    "crop_regions": 0,
                    "crop_area_pct": 0.0,
                    "crop_strokes": 0,
                    "hybrid_ms": round(elapsed_ms, 2),
                },
            )

        merged_clusters = _merge_boxes(candidates, merge_gap_pt=8.0)

        plan = HybridCropPlan(enabled=True)
        pdf_mtime = raw_pdf.stat().st_mtime
        page_idx = max(0, int(page.page_number) - 1)
        total_crop_area_pt = 0.0
        region_details: List[Dict[str, Any]] = []

        doc = pymupdf.open(str(raw_pdf))
        try:
            if page_idx >= len(doc):
                return HybridCropPlan(enabled=False, metrics={"reason": "page_out_of_range"})
            fitz_page = doc[page_idx]
            page_rect = fitz_page.rect
            actual_page_area = max(1.0, page_rect.width * page_rect.height)

            for cl in merged_clusters:
                ux0, uy0, ux1, uy1 = cl["bbox_pt"]
                in_tbl = bool(cl["inside_table"])
                pad = 0.5 if (in_tbl or cl["kind"] == "image") else 3.0

                rx0 = max(page_rect.x0, ux0 - pad)
                ry0 = max(page_rect.y0, uy0 - pad)
                rx1 = min(page_rect.x1, ux1 + pad)
                ry1 = min(page_rect.y1, uy1 + pad)

                # Prevent diagram padding / touching arrows from bleeding into an adjacent structured TableElement
                if not in_tbl and cl["kind"] == "diagram":
                    for tx0, ty0, tx1, ty1 in table_bboxes_pt:
                        if ry1 > ty0 and ry0 < ty1 and rx1 > tx0 and rx0 < tx1:
                            if ux0 >= tx1 - 12.0 and rx1 > tx1 + 6.0:
                                rx0 = max(rx0, tx1 + 0.8)
                            elif ux1 <= tx0 + 12.0 and rx0 < tx0 - 6.0:
                                rx1 = min(rx1, tx0 - 0.8)
                            elif uy0 >= ty1 - 12.0 and ry1 > ty1 + 6.0:
                                ry0 = max(ry0, ty1 + 0.8)
                            elif uy1 <= ty0 + 12.0 and ry0 < ty0 - 6.0:
                                ry1 = min(ry1, ty0 - 0.8)

                clip_rect = pymupdf.Rect(rx0, ry0, rx1, ry1)
                if clip_rect.width <= 1.0 or clip_rect.height <= 1.0:
                    continue

                # If cluster is a single pure un-overlaid ImageElement with an extracted asset on disk,
                # vectorize at its exact embedded raster pixels without PyMuPDF resampling blur so
                # 1px Matplotlib gridlines and smooth anti-aliased chart rings remain 100% solid.
                used_raw_asset = False
                crop_dpi = self._choose_crop_dpi(clip_rect.width, clip_rect.height)
                if cl["kind"] == "image" and len(cl["elem_refs"]) == 1:
                    img_el = cl["elem_refs"][0]
                    has_pdf_text_inside = any(
                        getattr(ot, "type", "") in ("paragraph", "heading", "list", "equation")
                        and getattr(ot, "bbox", None)
                        and len(ot.bbox) == 4
                        and _overlap_ratio(tuple(float(v) for v in ot.bbox), (ux0, uy0, ux1, uy1)) >= 0.25
                        for ot in clean_elements
                    )
                    asset_path = self._resolve_raw_image_asset(doc_id, str(getattr(img_el, "file_path", "")))
                    if not has_pdf_text_inside and asset_path is not None:
                        raw_bgr = cv2.imread(str(asset_path))
                        if raw_bgr is not None and raw_bgr.size > 0 and max(raw_bgr.shape[:2]) >= 80:
                            # Use unpadded exact image bbox when rendering directly from extracted asset
                            clip_rect = pymupdf.Rect(ux0, uy0, ux1, uy1)
                            # Match ImageVectorizer native ~140 DPI physical scale on embedded charts
                            nat_dpi = max(125.0, min(160.0, (raw_bgr.shape[1] * 72.0) / max(1.0, clip_rect.width)))
                            crop_dpi = int(round(nat_dpi))
                            r_key = ("raw_asset", str(asset_path), pdf_mtime, crop_dpi, diagram_vector_mode, image_vector_mode)
                            norm_strokes, w_px, h_px = _HYBRID_CROP_CACHE.get(r_key) or self._vectorize_bgr_crop(
                                cache_key=r_key,
                                img_bgr=raw_bgr,
                                eff_dpi=nat_dpi,
                                kind="image",
                                diagram_vector_mode=diagram_vector_mode,
                                image_vector_mode=image_vector_mode,
                            )
                            used_raw_asset = True

                if not used_raw_asset:
                    norm_strokes, w_px, h_px = self._vectorize_pdf_clip(
                        pdf_path=raw_pdf,
                        pdf_mtime=pdf_mtime,
                        fitz_page=fitz_page,
                        page_num_1based=page_idx + 1,
                        clip_rect=clip_rect,
                        crop_dpi=crop_dpi,
                        kind=cl["kind"],
                        diagram_vector_mode=diagram_vector_mode,
                        image_vector_mode=image_vector_mode,
                    )

                if not norm_strokes:
                    # Fallback safety: leave original native elements intact if binarization yielded zero strokes
                    continue

                target_x0 = clip_rect.x0 * PT_TO_MM * global_scale + offset_x
                target_y0 = clip_rect.y0 * PT_TO_MM * global_scale + offset_y
                target_w_mm = clip_rect.width * PT_TO_MM * global_scale
                target_h_mm = clip_rect.height * PT_TO_MM * global_scale

                mapped_count = 0
                for nst in norm_strokes:
                    pts_mm = [
                        (
                            round(target_x0 + nx * target_w_mm, 3),
                            round(target_y0 + ny * target_h_mm, 3),
                        )
                        for nx, ny in nst
                    ]
                    if len(pts_mm) >= 2:
                        plan.strokes_mm.append(pts_mm)
                        mapped_count += 1

                if mapped_count == 0:
                    continue

                clip_tuple = (clip_rect.x0, clip_rect.y0, clip_rect.x1, clip_rect.y1)
                core_tuple = (ux0, uy0, ux1, uy1)
                plan.regions.append(
                    HybridCropRegion(
                        rect_pt=clip_tuple,
                        core_rect_pt=core_tuple,
                        kind=cl["kind"],
                        source_ids=cl["source_ids"],
                        inside_table=in_tbl,
                    )
                )
                plan.suppressed_rects_pt.append(clip_tuple)
                plan.core_rects_pt.append(core_tuple)
                for ref_el in cl["elem_refs"]:
                    plan.suppressed_elem_ids.add(id(ref_el))

                total_crop_area_pt += clip_rect.width * clip_rect.height
                region_details.append(
                    {
                        "ids": cl["source_ids"],
                        "kind": cl["kind"],
                        "dpi": crop_dpi,
                        "px": f"{w_px}x{h_px}",
                        "strokes": mapped_count,
                    }
                )
        finally:
            doc.close()

        # Mark standalone text/heading/list/equation elements whose entire footprint sits inside a cropped region.
        # (Partial blocks keep their outer prose lines and strip interior diagram lines via filter_positioned_lines.)
        if plan.suppressed_rects_pt:
            for el in clean_elements:
                e_type = getattr(el, "type", "")
                if e_type not in ("paragraph", "heading", "list", "equation"):
                    continue
                eb = getattr(el, "bbox", None)
                if not eb or len(eb) != 4:
                    continue
                ex0, ey0, ex1, ey1 = float(eb[0]), float(eb[1]), float(eb[2]), float(eb[3])
                if ex1 <= ex0 or ey1 <= ey0:
                    continue
                ecx = 0.5 * (ex0 + ex1)
                ecy = 0.5 * (ey0 + ey1)
                el_lines = getattr(el, "positioned_lines", None)
                for r_idx, r_pt in enumerate(plan.suppressed_rects_pt):
                    ux0, uy0, ux1, uy1 = plan.core_rects_pt[r_idx]
                    ov = _overlap_ratio((ex0, ey0, ex1, ey1), r_pt)
                    inside_core = (ux0 - 1.5) <= ecx <= (ux1 + 1.5) and (uy0 - 1.5) <= ecy <= (uy1 + 1.5)
                    # Only skip whole block if it has no partial outer lines (or nearly all lines are inside)
                    if ov >= 0.72 or (inside_core and (not el_lines or len(el_lines) <= 2)):
                        plan.suppressed_elem_ids.add(id(el))
                        break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        plan.metrics = {
            "crop_regions": len(plan.regions),
            "crop_area_pct": round(min(100.0, (total_crop_area_pt / actual_page_area) * 100.0), 2),
            "crop_strokes": len(plan.strokes_mm),
            "hybrid_ms": round(elapsed_ms, 2),
            "regions": region_details,
        }
        return plan
