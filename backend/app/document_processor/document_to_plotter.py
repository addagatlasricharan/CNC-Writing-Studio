import cv2
import numpy as np
import math
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Union, Literal
from pydantic import BaseModel, Field

from app.core.config import WORKSPACE_DIR, STORAGE_DIR
from app.models.document_schemas import (
    IntermediateDocument,
    DocumentPage,
    DocumentElement,
    HeadingElement,
    ParagraphElement,
    ListElement,
    TableElement,
    ImageElement,
    EquationElement,
    DiagramElement,
)
from app.models.schemas import (
    PageLayoutConfig,
    StrokeStyle,
    HumanizeConfig,
    RenderingOptions,
    RenderedStrokes,
    BoundingBox,
    MachineSettings,
    SVGGenerationOptions,
    SVGOutput,
    GCodeOutput,
    SimulationResult,
    ExtractedLine,
    ExtractedContent,
)
from app.document_processor.processor import PageEnvelopeNegotiator, BoundaryClampedWordWrapper
from app.renderer.stroke_engine import StrokeEngine
from app.svg_generator.svg_service import SVGService
from app.gcode_generator.gcode_service import GCodeService
from app.simulator.toolpath_simulator import ToolpathSimulator
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
from app.document_processor.ocr_helper import OcrService

logger = logging.getLogger(__name__)


class DocumentToPlotterOptions(BaseModel):
    """
    Options controlling document conversion to plotter vector geometry.
    """
    page_number: int = Field(default=1, ge=1, description="1-based page number to convert and plot")
    target_layout: Optional[PageLayoutConfig] = None
    style: StrokeStyle = Field(default_factory=StrokeStyle)
    humanize: HumanizeConfig = Field(default_factory=lambda: HumanizeConfig(enabled=False))
    machine: MachineSettings = Field(default_factory=MachineSettings)
    svg: SVGGenerationOptions = Field(default_factory=SVGGenerationOptions)
    auto_fit_bed: bool = Field(default=True, description="Scale/orient to guarantee fitting within CNC bed limits")
    diagram_vector_mode: Literal["centerline", "outline"] = Field(default="centerline")
    image_vector_mode: Literal["centerline", "outline"] = Field(default="outline")
    suppress_duplicates: bool = Field(default=True, description="Suppress duplicate text overlapping diagrams/tables")
    suppression_threshold: float = Field(default=0.80, ge=0.5, le=1.0, description="Intersection area ratio threshold for duplicate suppression")


class DocumentToPlotterResponse(BaseModel):
    """
    Complete plotter job payload resulting from unified document conversion.
    """
    document_id: str
    filename: str
    source_type: str
    page_number: int
    total_pages: int
    element_counts: Dict[str, int]
    rendered: RenderedStrokes
    svg: SVGOutput
    gcode: GCodeOutput
    simulation: SimulationResult
    warnings: List[str] = Field(default_factory=list)


class DocumentToPlotterConverter:
    """
    Translates structured IntermediateDocument / DocumentPage representations
    into single-stroke plotter vector geometries, unified SVG, validated G-code,
    and kinematic simulation toolpaths with true 2D spatial layout preservation,
    automatic word spacing restoration, typography hierarchy, deduplication,
    and strict bed work area limits.
    """

    def __init__(self):
        self.stroke_engine = StrokeEngine()
        self.svg_service = SVGService()
        self.gcode_service = GCodeService()
        self.simulator = ToolpathSimulator()
        self.envelope_negotiator = PageEnvelopeNegotiator()

    def convert_document(
        self,
        int_doc: IntermediateDocument,
        options: Optional[DocumentToPlotterOptions] = None,
    ) -> DocumentToPlotterResponse:
        opts = options or DocumentToPlotterOptions()
        total_pages = len(int_doc.pages)
        if total_pages == 0:
            raise ValueError(f"Document {int_doc.document_id} contains no pages.")

        page_idx = max(0, min(opts.page_number - 1, total_pages - 1))
        page = int_doc.pages[page_idx]

        return self.convert_page(
            page=page,
            doc_id=int_doc.document_id,
            filename=int_doc.filename,
            source_type=int_doc.source_type,
            total_pages=total_pages,
            options=opts,
        )

    def _get_element_bbox_mm(
        self, elem: Any, page: DocumentPage, source_type: str
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Extracts and converts element bounding box into source millimeters.
        Handles pixels (scanned images), points (PyMuPDF), and mm.
        """
        bbox = getattr(elem, "bbox", None)
        if not bbox or len(bbox) != 4:
            return None

        x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if x1 <= x0 or y1 <= y0:
            return None

        # Image/scanned: bbox coordinates are in pixels (assuming 96 DPI -> 0.264 mm/px)
        if source_type == "image" or getattr(page, "has_scanned_content", False):
            px_to_mm = 0.264
            return (round(x0 * px_to_mm, 2), round(y0 * px_to_mm, 2), round(x1 * px_to_mm, 2), round(y1 * px_to_mm, 2))

        # PDF: bbox coordinates are in PyMuPDF points (72 DPI)
        if source_type == "pdf":
            scale_x = page.width_mm / max(1.0, page.width_pt)
            scale_y = page.height_mm / max(1.0, page.height_pt)
            return (round(x0 * scale_x, 2), round(y0 * scale_y, 2), round(x1 * scale_x, 2), round(y1 * scale_y, 2))

        # Already in mm or DOCX flow coordinates
        return (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))

    def _deduplicate_and_filter_elements(
        self,
        elements: List[DocumentElement],
        page: DocumentPage,
        source_type: str,
        warnings: List[str],
        options: Optional[DocumentToPlotterOptions] = None,
    ) -> List[DocumentElement]:
        """
        Implements region ownership and duplicate-content detection:
        1. Identifies text elements that fall inside table bounding boxes and suppresses
           them from independent rendering (preventing duplicate table text).
        2. Identifies text elements (labels, annotations) whose bounding box is mostly
           contained (rho >= suppression_threshold, default 0.80) inside a diagram or
           image element, suppressing independent text rendering to prevent duplicate strokes.
        3. Deduplicates identical duplicate figures and duplicate text strings at the same coordinates.
        4. Filters out whitespace-only elements.
        """
        opts = options or DocumentToPlotterOptions()
        suppress_enabled = getattr(opts, "suppress_duplicates", True)
        suppression_threshold = getattr(opts, "suppression_threshold", 0.80)

        # Step 1: Collect Table Bboxes
        table_bboxes: List[Tuple[float, float, float, float]] = []
        for elem in elements:
            if getattr(elem, "type", "") == "table":
                t_bbox = self._get_element_bbox_mm(elem, page, source_type)
                if t_bbox:
                    table_bboxes.append(t_bbox)

        # Step 2: Collect Local Figure/Diagram Bboxes
        figure_bboxes: List[Tuple[float, float, float, float, str, str]] = []
        seen_figure_bboxes: List[Tuple[float, float, float, float]] = []
        page_area = max(100.0, page.width_mm * page.height_mm)

        for elem in elements:
            e_type = getattr(elem, "type", "")
            if e_type in ["image", "diagram"] or getattr(elem, "is_diagram", False):
                # Only consider figures that are actually configured to render strokes
                if e_type == "diagram" and getattr(opts, "diagram_vector_mode", "centerline") == "none":
                    continue
                if e_type == "image" and getattr(opts, "image_vector_mode", "outline") == "none":
                    continue

                # If diagram was already cleaned of text (e.g. ImageParser masked recognized text),
                # its vector strokes contain only graphics. Do not suppress editable text inside it.
                is_text_clean = bool(
                    getattr(elem, "vector_strokes", None) or "clean" in getattr(elem, "file_path", "")
                )
                if is_text_clean:
                    continue

                f_bbox = self._get_element_bbox_mm(elem, page, source_type)
                if f_bbox:
                    fx0, fy0, fx1, fy1 = f_bbox
                    fw = fx1 - fx0
                    fh = fy1 - fy0
                    f_area = fw * fh
                    # Only localized illustrations/diagrams, not full-page backgrounds (area < 85% page)
                    if f_area < 0.85 * page_area and fw >= 8.0 and fh >= 8.0:
                        fig_id = getattr(elem, "id", getattr(elem, "diagram_id", getattr(elem, "image_id", "fig")))
                        figure_bboxes.append((fx0, fy0, fx1, fy1, str(fig_id), e_type))

        filtered: List[DocumentElement] = []
        seen_text_positions: List[Tuple[str, float, float]] = []

        for elem in elements:
            e_type = getattr(elem, "type", "")

            # Deduplicate redundant duplicate figures at virtually same position
            if e_type in ["image", "diagram"] or getattr(elem, "is_diagram", False):
                f_bbox = self._get_element_bbox_mm(elem, page, source_type)
                if f_bbox:
                    is_dup_fig = False
                    for s_bx0, s_by0, s_bx1, s_by1 in seen_figure_bboxes:
                        if abs(f_bbox[0] - s_bx0) < 2.0 and abs(f_bbox[1] - s_by0) < 2.0 and \
                           abs(f_bbox[2] - s_bx1) < 2.0 and abs(f_bbox[3] - s_by1) < 2.0:
                            is_dup_fig = True
                            break
                    if is_dup_fig:
                        warnings.append(f"Suppressed redundant duplicate {e_type} element at [{f_bbox[0]:.1f}, {f_bbox[1]:.1f}].")
                        continue
                    seen_figure_bboxes.append(f_bbox)

            # If element is text and falls inside a table bounding box, suppress it
            if e_type in ["paragraph", "heading", "equation"] and table_bboxes and suppress_enabled:
                e_bbox = self._get_element_bbox_mm(elem, page, source_type)
                if e_bbox:
                    cx = (e_bbox[0] + e_bbox[2]) / 2.0
                    cy = (e_bbox[1] + e_bbox[3]) / 2.0
                    in_table = False
                    for tx0, ty0, tx1, ty1 in table_bboxes:
                        if (tx0 - 1.0) <= cx <= (tx1 + 1.0) and (ty0 - 1.0) <= cy <= (ty1 + 1.0):
                            in_table = True
                            break
                    if in_table:
                        raw_text = getattr(elem, "content", "").strip()
                        warnings.append(f"Suppressed text '{raw_text[:25]}' contained inside table boundary.")
                        continue

            # If element is text and is mostly contained inside a diagram/figure, suppress it
            if e_type in ["paragraph", "heading", "equation"] and figure_bboxes and suppress_enabled:
                e_bbox = self._get_element_bbox_mm(elem, page, source_type)
                if e_bbox:
                    ex0, ey0, ex1, ey1 = e_bbox
                    text_area = max(1.0, (ex1 - ex0) * (ey1 - ey0))
                    in_figure = False
                    for fx0, fy0, fx1, fy1, fig_id, fig_type in figure_bboxes:
                        ix0 = max(ex0, fx0)
                        iy0 = max(ey0, fy0)
                        ix1 = min(ex1, fx1)
                        iy1 = min(ey1, fy1)
                        if ix1 > ix0 and iy1 > iy0:
                            intersection_area = (ix1 - ix0) * (iy1 - iy0)
                            rho = intersection_area / text_area
                            if rho >= suppression_threshold:
                                raw_text = getattr(elem, "content", "").strip()
                                # Source-aware protection: legitimate figure/table captions must not be deleted
                                is_caption = any(raw_text.lower().startswith(p) for p in ["figure ", "fig. ", "table ", "diagram "])
                                if is_caption and rho < 0.98:
                                    continue
                                warnings.append(
                                    f"Suppressed duplicate text '{raw_text[:25]}' (containment rho={rho:.2f} >= {suppression_threshold:.2f}) "
                                    f"contained in {fig_type} '{fig_id}'."
                                )
                                in_figure = True
                                break
                    if in_figure:
                        continue

            # Check duplicate text strings at same position
            if e_type in ["paragraph", "heading"]:
                raw_text = getattr(elem, "content", "").strip()
                if not raw_text:
                    continue
                norm_text = OcrService.restore_word_spaces(raw_text).lower()
                e_bbox = self._get_element_bbox_mm(elem, page, source_type)
                pos_x = e_bbox[0] if e_bbox else 0.0
                pos_y = e_bbox[1] if e_bbox else 0.0

                is_dup = False
                for s_text, sx, sy in seen_text_positions:
                    if s_text == norm_text and abs(pos_x - sx) < 4.0 and abs(pos_y - sy) < 4.0:
                        is_dup = True
                        break
                if is_dup:
                    continue

                seen_text_positions.append((norm_text, pos_x, pos_y))

            filtered.append(elem)

        return filtered

    def convert_page(
        self,
        page: DocumentPage,
        doc_id: str,
        filename: str = "document",
        source_type: str = "pdf",
        total_pages: int = 1,
        options: Optional[DocumentToPlotterOptions] = None,
    ) -> DocumentToPlotterResponse:
        opts = options or DocumentToPlotterOptions()
        warnings: List[str] = []

        # 1. Page Dimensions & Envelope Setup
        is_scanned = bool(getattr(page, "is_scanned", False) or source_type == "image")
        src_w = page.width_mm if page.width_mm > 10.0 else 210.0
        src_h = page.height_mm if page.height_mm > 10.0 else 297.0
        machine = opts.machine

        bed_w = machine.work_area_x_max
        bed_h = machine.work_area_y_max

        if opts.target_layout:
            layout = opts.target_layout
            target_w = min(layout.page_width_mm, bed_w)
            target_h = min(layout.page_height_mm, bed_h)
        else:
            target_w = bed_w
            target_h = bed_h
            layout = PageLayoutConfig(
                page_width_mm=bed_w,
                page_height_mm=bed_h,
                margin_top_mm=15.0,
                margin_bottom_mm=15.0,
                margin_left_mm=15.0,
                margin_right_mm=15.0,
            )

        margin_l = layout.margin_left_mm
        margin_r = layout.margin_right_mm
        margin_t = layout.margin_top_mm
        margin_b = layout.margin_bottom_mm
        usable_w = max(10.0, target_w - margin_l - margin_r)
        usable_h = max(10.0, target_h - margin_t - margin_b)

        # 2. Compute Global Scale and Affine Translation to fit/center on printable page area
        if opts.auto_fit_bed:
            scale_x = usable_w / src_w
            scale_y = usable_h / src_h
            if src_w <= usable_w and src_h <= usable_h:
                global_scale = 1.0
            else:
                global_scale = min(scale_x, scale_y)

            offset_x = margin_l + (usable_w - (src_w * global_scale)) / 2.0
            offset_y = margin_t + (usable_h - (src_h * global_scale)) / 2.0
        else:
            global_scale = 1.0
            offset_x = margin_l
            offset_y = margin_t

        # 3. Deduplicate elements & Determine Layout Mode (2D spatial vs Flow)
        clean_elements = self._deduplicate_and_filter_elements(page.elements, page, source_type, warnings, options=opts)

        # Check if page elements have 2D bounding boxes
        elements_with_bbox = [
            (elem, self._get_element_bbox_mm(elem, page, source_type))
            for elem in clean_elements
        ]
        valid_bboxes = [b for _, b in elements_with_bbox if b is not None]
        use_2d_layout = len(valid_bboxes) >= 2

        wrapper = BoundaryClampedWordWrapper(font_family=opts.style.font_family)
        all_strokes: List[List[Tuple[float, float]]] = []
        element_counts: Dict[str, int] = {
            "headings": 0,
            "paragraphs": 0,
            "lists": 0,
            "tables": 0,
            "images": 0,
            "diagrams": 0,
            "equations": 0,
        }

        base_font_size = opts.style.font_size_mm
        base_line_spacing = opts.style.line_spacing_mm
        current_flow_y = margin_t

        # 4. Render Elements
        for elem, bbox_mm in elements_with_bbox:
            elem_type = getattr(elem, "type", "paragraph")

            # --- A. Headings ---
            if elem_type == "heading":
                element_counts["headings"] += 1
                raw_text = getattr(elem, "content", "").strip()
                if not raw_text:
                    continue
                clean_text = OcrService.restore_word_spaces(raw_text) if is_scanned else raw_text
                level = getattr(elem, "level", 1)
                h_scale = {1: 1.45, 2: 1.25, 3: 1.12}.get(level, 1.05)

                if use_2d_layout and bbox_mm:
                    bx0, by0, bx1, by1 = bbox_mm
                    tgt_x = bx0 * global_scale + offset_x
                    raw_y = by0 * global_scale + offset_y
                    tgt_y = max(raw_y, current_flow_y)
                    tgt_w = max(10.0, (bx1 - bx0) * global_scale)
                    tgt_h = (by1 - by0) * global_scale
                    # In 2D spatial layout, allow text width to extend naturally to printable right margin to prevent line collision
                    avail_w = max(tgt_w, (target_w - margin_r) - tgt_x)
                    formatting = getattr(elem, "formatting", None)
                    font_pt = getattr(formatting, "font_size_pt", None) if formatting else None
                    if font_pt and font_pt > 0:
                        font_sz = max(2.8, min(4.4, round(font_pt * 0.25, 2)))
                    else:
                        num_lines = max(1, len([l for l in clean_text.split('\n') if l.strip()]))
                        line_h = tgt_h / num_lines
                        font_sz = max(2.8, min(4.2, round(line_h * 0.70, 2)))
                    line_sp = round(font_sz * 1.35, 2)

                    # Check if heading was horizontally centered in the original page
                    page_mid_x = target_w / 2.0
                    elem_mid_x = ((bx0 + bx1) / 2.0) * global_scale + offset_x
                    is_centered = (abs(elem_mid_x - page_mid_x) < 18.0) or (level == 1 and tgt_x > margin_l + 10.0)

                    if is_centered:
                        h_lines = [l.strip() for l in clean_text.split('\n') if l.strip()]
                        cur_h_y = tgt_y
                        for hl in h_lines:
                            words = hl.split()
                            line_w = sum(wrapper.measure_word_width(w, font_sz) for w in words) + max(0, len(words) - 1) * wrapper.word_spacing_mm
                            centered_x = round(max(margin_l, (target_w - line_w) / 2.0), 2)
                            h_strokes, next_y = self._render_text_block(
                                hl, centered_x, cur_h_y, line_w + 6.0, font_sz, line_sp, wrapper, layout, opts
                            )
                            all_strokes.extend(h_strokes)
                            cur_h_y = next_y + 1.2
                        current_flow_y = max(current_flow_y, cur_h_y + 2.5)
                    else:
                        h_strokes, next_y = self._render_text_block(
                            clean_text, tgt_x, tgt_y, avail_w, font_sz, line_sp, wrapper, layout, opts
                        )
                        all_strokes.extend(h_strokes)
                        current_flow_y = max(current_flow_y, next_y + 2.0)
                else:
                    font_sz = round(base_font_size * h_scale, 2)
                    line_sp = round(font_sz * 1.45, 2)
                    current_flow_y += 3.0
                    h_strokes, next_y = self._render_text_block(
                        clean_text, margin_l, current_flow_y, usable_w, font_sz, line_sp, wrapper, layout, opts
                    )
                    all_strokes.extend(h_strokes)
                    current_flow_y = next_y + 2.0

            # --- B. Paragraphs ---
            elif elem_type == "paragraph":
                element_counts["paragraphs"] += 1
                raw_text = getattr(elem, "content", "").strip()
                if not raw_text:
                    continue
                clean_text = OcrService.restore_word_spaces(raw_text) if is_scanned else raw_text

                if use_2d_layout and bbox_mm:
                    bx0, by0, bx1, by1 = bbox_mm
                    tgt_x = bx0 * global_scale + offset_x
                    raw_y = by0 * global_scale + offset_y
                    tgt_y = max(raw_y, current_flow_y)
                    tgt_w = max(10.0, (bx1 - bx0) * global_scale)
                    tgt_h = (by1 - by0) * global_scale
                    avail_w = max(tgt_w, (target_w - margin_r) - tgt_x)
                    formatting = getattr(elem, "formatting", None)
                    font_pt = getattr(formatting, "font_size_pt", None) if formatting else None
                    if font_pt and font_pt > 0:
                        font_sz = max(2.4, min(3.3, round(font_pt * 0.22, 2)))
                    else:
                        num_lines = max(1, len([l for l in clean_text.split('\n') if l.strip()]), int(math.ceil(len(clean_text.split()) / 9.0)))
                        line_h = tgt_h / num_lines
                        font_sz = max(2.4, min(3.2, round(line_h * 0.65, 2)))
                    line_sp = round(font_sz * 1.35, 2)
                    p_strokes, next_y = self._render_text_block(
                        clean_text, tgt_x, tgt_y, avail_w, font_sz, line_sp, wrapper, layout, opts
                    )
                    all_strokes.extend(p_strokes)
                    current_flow_y = max(current_flow_y, next_y + 1.5)
                else:
                    p_strokes, next_y = self._render_text_block(
                        clean_text, margin_l, current_flow_y, usable_w, base_font_size, base_line_spacing, wrapper, layout, opts
                    )
                    all_strokes.extend(p_strokes)
                    current_flow_y = next_y + 3.0

            # --- C. Lists ---
            elif elem_type == "list":
                element_counts["lists"] += 1
                list_type = getattr(elem, "list_type", "bullet")
                items = getattr(elem, "items", [])
                indent_mm = 5.0

                start_x = margin_l
                start_y = current_flow_y
                if use_2d_layout and bbox_mm:
                    bx0, by0, bx1, _ = bbox_mm
                    start_x = bx0 * global_scale + offset_x
                    raw_y = by0 * global_scale + offset_y
                    start_y = max(raw_y, current_flow_y)
                    usable_list_w = (bx1 - bx0) * global_scale
                    usable_list_w = max(usable_list_w, (target_w - margin_r) - start_x)
                else:
                    usable_list_w = usable_w

                list_font_sz = round(min(base_font_size * 0.72, 2.9), 2)
                list_line_sp = round(list_font_sz * 1.35, 2)
                cur_item_y = start_y
                for i, item_text in enumerate(items):
                    clean_item = OcrService.restore_word_spaces(str(item_text).strip()) if is_scanned else str(item_text).strip()
                    if not clean_item:
                        continue

                    bullet_str = f"{i + 1}. " if list_type == "numbered" else "• "
                    bullet_strokes, _ = self._render_text_block(
                        bullet_str, start_x, cur_item_y, indent_mm, list_font_sz, list_line_sp, wrapper, layout, opts
                    )
                    all_strokes.extend(bullet_strokes)

                    body_strokes, next_y = self._render_text_block(
                        clean_item, start_x + indent_mm, cur_item_y, usable_list_w - indent_mm, list_font_sz, list_line_sp, wrapper, layout, opts
                    )
                    all_strokes.extend(body_strokes)
                    cur_item_y = next_y + 1.2

                current_flow_y = max(current_flow_y, cur_item_y + 2.0)

            # --- D. Equations ---
            elif elem_type == "equation":
                element_counts["equations"] += 1
                eq_text = getattr(elem, "content", "").strip()
                if eq_text:
                    clean_eq = OcrService.restore_word_spaces(eq_text) if is_scanned else eq_text
                    eq_norm = OcrService.normalize_text(clean_eq)
                    eq_font_size = round(base_font_size * 1.08, 2)

                    if use_2d_layout and bbox_mm:
                        bx0, by0, bx1, by1 = bbox_mm
                        tgt_x = bx0 * global_scale + offset_x
                        raw_y = by0 * global_scale + offset_y
                        tgt_y = max(raw_y, current_flow_y)
                        tgt_w = (bx1 - bx0) * global_scale
                        eq_strokes, next_y = self._render_text_block(
                            eq_norm, tgt_x, tgt_y, tgt_w, eq_font_size, eq_font_size * 1.35, wrapper, layout, opts
                        )
                        current_flow_y = max(current_flow_y, next_y + 2.0)
                    else:
                        eq_strokes, next_y = self._render_text_block(
                            eq_norm, margin_l + 10.0, current_flow_y, usable_w - 20.0, eq_font_size, eq_font_size * 1.4, wrapper, layout, opts
                        )
                        current_flow_y = next_y + 3.0
                    all_strokes.extend(eq_strokes)

            # --- E. Tables ---
            elif elem_type == "table":
                element_counts["tables"] += 1
                if use_2d_layout and bbox_mm:
                    bx0, by0, bx1, _ = bbox_mm
                    tbl_x = bx0 * global_scale + offset_x
                    raw_y = by0 * global_scale + offset_y
                    tbl_y = max(raw_y, current_flow_y)
                    tbl_w = (bx1 - bx0) * global_scale
                else:
                    tbl_x = margin_l
                    tbl_y = current_flow_y
                    tbl_w = usable_w

                tbl_strokes, next_y = self._render_table_element(
                    elem=elem,
                    start_x=tbl_x,
                    start_y=tbl_y,
                    usable_width=tbl_w,
                    base_font_size=base_font_size,
                    wrapper=wrapper,
                    layout=layout,
                    options=opts,
                )
                all_strokes.extend(tbl_strokes)
                current_flow_y = max(current_flow_y, next_y + 4.0)

            # --- F. Diagrams & Images ---
            elif elem_type in ["image", "diagram"]:
                is_diagram = (elem_type == "diagram") or getattr(elem, "is_diagram", False)
                if is_diagram:
                    element_counts["diagrams"] += 1
                else:
                    element_counts["images"] += 1

                # If element already has pre-vectorized strokes (e.g. from ImageParser clean crop)
                pre_strokes = getattr(elem, "vector_strokes", None)
                pre_mode = getattr(elem, "vectorization_mode", None)
                target_mode = opts.diagram_vector_mode if is_diagram else opts.image_vector_mode
                use_pre_strokes = bool(
                    pre_strokes and len(pre_strokes) > 0 and (pre_mode is None or pre_mode == target_mode)
                )

                if use_pre_strokes:
                    # Strokes are in source document millimeters. Apply global scale and offset
                    max_stroke_y = 0.0
                    for stroke in pre_strokes:
                        mapped_stroke = []
                        for px, py in stroke:
                            mx = round(px * global_scale + offset_x, 3)
                            my = round(py * global_scale + offset_y, 3)
                            if my > max_stroke_y:
                                max_stroke_y = my
                            mapped_stroke.append((mx, my))
                        if len(mapped_stroke) >= 2:
                            all_strokes.append(mapped_stroke)
                    desc = getattr(elem, "description", "")
                    if "Card Border" not in desc and "Page Frame" not in desc:
                        if max_stroke_y > current_flow_y:
                            current_flow_y = max_stroke_y + 4.0
                else:
                    # Vectorize image asset
                    if use_2d_layout and bbox_mm:
                        bx0, by0, bx1, by1 = bbox_mm
                        img_x = bx0 * global_scale + offset_x
                        raw_y = by0 * global_scale + offset_y
                        img_y = max(raw_y, current_flow_y)
                        img_w = max(15.0, (bx1 - bx0) * global_scale)
                        img_h = max(15.0, (by1 - by0) * global_scale)
                    else:
                        img_x = margin_l
                        img_y = current_flow_y
                        img_w = usable_w
                        img_h = usable_h

                    img_strokes, next_y = self._render_image_element(
                        elem=elem,
                        doc_id=doc_id,
                        start_x=img_x,
                        start_y=img_y,
                        usable_width=img_w,
                        usable_height=img_h,
                        is_diagram=is_diagram,
                        options=opts,
                        warnings=warnings,
                    )
                    all_strokes.extend(img_strokes)
                    current_flow_y = max(current_flow_y, next_y + 4.0)

        # 5. Work-Area Safety and Bed Limit Clamping
        all_strokes, final_bounds = self._enforce_bed_limits(
            strokes=all_strokes,
            machine=machine,
            layout=layout,
            warnings=warnings,
        )

        rendered = RenderedStrokes(
            strokes=all_strokes,
            bounds=final_bounds,
            stroke_count=len(all_strokes),
            point_count=sum(len(s) for s in all_strokes),
            layout=layout,
        )

        # 6. Generate SVG, G-Code, and Simulation
        svg_out = self.svg_service.generate(rendered, opts.svg)
        gcode_out = self.gcode_service.validate_and_generate(
            rendered,
            machine,
            filename=f"{Path(filename).stem}_p{page.page_number}.gcode",
        )
        sim_result = self.simulator.simulate(
            gcode_out.gcode,
            default_pen_up_z=machine.pen_up_z,
            rapid_feed_z=machine.feed_rate_z_rapid,
            rapid_feed_xy=machine.feed_rate_travel,
        )

        return DocumentToPlotterResponse(
            document_id=doc_id,
            filename=filename,
            source_type=source_type,
            page_number=page.page_number,
            total_pages=total_pages,
            element_counts=element_counts,
            rendered=rendered,
            svg=svg_out,
            gcode=gcode_out,
            simulation=sim_result,
            warnings=warnings,
        )

    def _render_text_block(
        self,
        text: str,
        start_x: float,
        start_y: float,
        usable_width: float,
        font_size_mm: float,
        line_spacing_mm: float,
        wrapper: BoundaryClampedWordWrapper,
        layout: PageLayoutConfig,
        options: DocumentToPlotterOptions,
    ) -> Tuple[List[List[Tuple[float, float]]], float]:
        """
        Wraps and renders a block of text into physical single-stroke vector polylines.
        """
        # Clamp text block width so text can never exceed the page right margin
        max_page_w = max(5.0, (layout.page_width_mm - layout.margin_right_mm) - start_x)
        safe_w = max(5.0, min(usable_width, max_page_w))
        sub_layout = PageLayoutConfig(
            page_width_mm=start_x + safe_w + layout.margin_right_mm,
            page_height_mm=start_y + 200.0,
            margin_left_mm=start_x,
            margin_right_mm=layout.margin_right_mm,
            margin_top_mm=start_y,
            margin_bottom_mm=10.0,
        )

        lines = wrapper.wrap(
            text=text,
            layout=sub_layout,
            font_size_mm=font_size_mm,
            line_spacing_mm=line_spacing_mm,
        )

        if not lines:
            return [], start_y

        content = ExtractedContent(
            lines=lines,
            total_lines=len(lines),
            word_count=len(text.split()),
            layout=sub_layout,
        )

        rend_options = RenderingOptions(
            layout=sub_layout,
            style=StrokeStyle(
                font_family=options.style.font_family,
                font_size_mm=font_size_mm,
                line_spacing_mm=line_spacing_mm,
                letter_spacing_mm=options.style.letter_spacing_mm,
                word_spacing_mm=options.style.word_spacing_mm,
            ),
            humanize=options.humanize,
        )

        res = self.stroke_engine.render(content, rend_options)
        last_y = lines[-1].y_position_mm if lines else start_y
        return res.strokes, last_y + (line_spacing_mm * 0.4)

    def _render_table_element(
        self,
        elem: TableElement,
        start_x: float,
        start_y: float,
        usable_width: float,
        base_font_size: float,
        wrapper: BoundaryClampedWordWrapper,
        layout: PageLayoutConfig,
        options: DocumentToPlotterOptions,
    ) -> Tuple[List[List[Tuple[float, float]]], float]:
        """
        Converts a table into vector border/grid lines and cell text strokes.
        """
        headers = [OcrService.restore_word_spaces(str(h).strip()) for h in (getattr(elem, "headers", []) or [])]
        rows = [
            [OcrService.restore_word_spaces(str(c).strip()) for c in r]
            for r in (getattr(elem, "rows", []) or [])
        ]

        num_cols = max(len(headers), max((len(r) for r in rows), default=0))
        if num_cols == 0:
            return [], start_y

        col_lens = [0] * num_cols
        for c in range(num_cols):
            h_len = len(headers[c]) if c < len(headers) else 0
            r_len = max((len(r[c]) if c < len(r) else 0 for r in rows), default=0)
            col_lens[c] = max(4, max(h_len, r_len))

        total_weight = sum(col_lens)
        col_widths = [(l / total_weight) * usable_width for l in col_lens]
        for i in range(num_cols):
            if col_widths[i] < 12.0:
                col_widths[i] = 12.0

        scale_w = usable_width / sum(col_widths)
        col_widths = [round(w * scale_w, 2) for w in col_widths]

        cell_font_size = round(min(base_font_size * 0.82, 3.2), 2)
        cell_line_spacing = round(cell_font_size * 1.35, 2)
        pad_x = 1.8
        pad_y = 1.6

        col_x_positions = [start_x]
        for w in col_widths:
            col_x_positions.append(round(col_x_positions[-1] + w, 2))

        table_x_end = col_x_positions[-1]
        all_table_strokes: List[List[Tuple[float, float]]] = []
        cur_row_y = start_y
        row_y_boundaries = [start_y]

        # 1. Render Headers
        if headers:
            max_lines_in_row = 1
            header_cell_lines = []
            for c in range(num_cols):
                h_text = headers[c] if c < len(headers) else ""
                col_w = col_widths[c] - (2 * pad_x)
                sub_l = PageLayoutConfig(
                    page_width_mm=col_x_positions[c] + col_widths[c],
                    page_height_mm=cur_row_y + 100.0,
                    margin_left_mm=col_x_positions[c] + pad_x,
                    margin_right_mm=0.0,
                    margin_top_mm=cur_row_y + pad_y,
                    margin_bottom_mm=0.0,
                )
                wrapped_lines = wrapper.wrap(h_text, sub_l, cell_font_size, cell_line_spacing)
                header_cell_lines.append((wrapped_lines, sub_l))
                if len(wrapped_lines) > max_lines_in_row:
                    max_lines_in_row = len(wrapped_lines)

            row_h = max(6.5, max_lines_in_row * cell_line_spacing + (2 * pad_y))

            for c, (w_lines, sub_l) in enumerate(header_cell_lines):
                if w_lines:
                    content = ExtractedContent(lines=w_lines, total_lines=len(w_lines), word_count=len(w_lines), layout=sub_l)
                    rend_opts = RenderingOptions(
                        layout=sub_l,
                        style=StrokeStyle(font_family=options.style.font_family, font_size_mm=cell_font_size, line_spacing_mm=cell_line_spacing),
                        humanize=HumanizeConfig(enabled=False),
                    )
                    r_res = self.stroke_engine.render(content, rend_opts)
                    all_table_strokes.extend(r_res.strokes)

            cur_row_y += row_h
            row_y_boundaries.append(round(cur_row_y, 2))

        # 2. Render Rows
        for r_idx, row in enumerate(rows):
            max_lines_in_row = 1
            row_cell_lines = []
            for c in range(num_cols):
                c_text = row[c] if c < len(row) else ""
                col_w = col_widths[c] - (2 * pad_x)
                sub_l = PageLayoutConfig(
                    page_width_mm=col_x_positions[c] + col_widths[c],
                    page_height_mm=cur_row_y + 100.0,
                    margin_left_mm=col_x_positions[c] + pad_x,
                    margin_right_mm=0.0,
                    margin_top_mm=cur_row_y + pad_y,
                    margin_bottom_mm=0.0,
                )
                wrapped_lines = wrapper.wrap(c_text, sub_l, cell_font_size, cell_line_spacing)
                row_cell_lines.append((wrapped_lines, sub_l))
                if len(wrapped_lines) > max_lines_in_row:
                    max_lines_in_row = len(wrapped_lines)

            row_h = max(5.5, max_lines_in_row * cell_line_spacing + (2 * pad_y))

            for c, (w_lines, sub_l) in enumerate(row_cell_lines):
                if w_lines:
                    content = ExtractedContent(lines=w_lines, total_lines=len(w_lines), word_count=len(w_lines), layout=sub_l)
                    rend_opts = RenderingOptions(
                        layout=sub_l,
                        style=StrokeStyle(font_family=options.style.font_family, font_size_mm=cell_font_size, line_spacing_mm=cell_line_spacing),
                        humanize=HumanizeConfig(enabled=False),
                    )
                    r_res = self.stroke_engine.render(content, rend_opts)
                    all_table_strokes.extend(r_res.strokes)

            cur_row_y += row_h
            row_y_boundaries.append(round(cur_row_y, 2))

        table_bottom_y = row_y_boundaries[-1]

        # 3. Draw Table Grid Lines
        all_table_strokes.append([
            (start_x, start_y),
            (table_x_end, start_y),
            (table_x_end, table_bottom_y),
            (start_x, table_bottom_y),
            (start_x, start_y),
        ])

        for y_b in row_y_boundaries[1:-1]:
            all_table_strokes.append([(start_x, y_b), (table_x_end, y_b)])

        if headers and len(row_y_boundaries) > 2:
            h_line_y = min(table_bottom_y, row_y_boundaries[1] + 0.6)
            all_table_strokes.append([(start_x, h_line_y), (table_x_end, h_line_y)])

        for x_col in col_x_positions[1:-1]:
            all_table_strokes.append([(x_col, start_y), (x_col, table_bottom_y)])

        return all_table_strokes, table_bottom_y

    def _render_image_element(
        self,
        elem: Union[ImageElement, DiagramElement],
        doc_id: str,
        start_x: float,
        start_y: float,
        usable_width: float,
        usable_height: float,
        is_diagram: bool,
        options: DocumentToPlotterOptions,
        warnings: List[str],
    ) -> Tuple[List[List[Tuple[float, float]]], float]:
        """
        Converts raster image or cropped diagram into physical vector strokes.
        Never vectorizes the entire page if a sub-region diagram is designated.
        """
        all_img_strokes: List[List[Tuple[float, float]]] = []
        file_path_str = getattr(elem, "file_path", "")

        img_file = self._resolve_image_path(doc_id, file_path_str)
        if not img_file or not img_file.exists():
            warnings.append(f"Graphic asset '{file_path_str}' could not be located; outline box drawn.")
            box_w = min(usable_width, 60.0)
            box_h = 30.0
            box_strokes = [
                [(start_x, start_y), (start_x + box_w, start_y), (start_x + box_w, start_y + box_h), (start_x, start_y + box_h), (start_x, start_y)],
                [(start_x, start_y), (start_x + box_w, start_y + box_h)],
                [(start_x + box_w, start_y), (start_x, start_y + box_h)],
            ]
            all_img_strokes.extend(box_strokes)
            return all_img_strokes, start_y + box_h + 3.0

        img_bgr = cv2.imread(str(img_file))
        if img_bgr is None or img_bgr.size == 0:
            warnings.append(f"Image asset '{img_file.name}' unreadable.")
            return [], start_y

        # Crop full-page images to element bbox ONLY when it is a full page capture
        # (do NOT crop pre-extracted embedded images from PDF or DOCX)
        bbox = getattr(elem, "bbox", None)
        is_extracted_asset = (
            img_file.name.startswith("pdf_")
            or img_file.name.startswith("docx_")
            or "diagram_clean" in img_file.name
        )
        if bbox and len(bbox) == 4 and not is_extracted_asset:
            h_img, w_img = img_bgr.shape[:2]
            cx0 = max(0, min(int(bbox[0]), w_img - 1))
            cy0 = max(0, min(int(bbox[1]), h_img - 1))
            cx1 = max(cx0 + 1, min(int(bbox[2]), w_img))
            cy1 = max(cy0 + 1, min(int(bbox[3]), h_img))
            if (cx1 - cx0) > 10 and (cy1 - cy0) > 10:
                img_bgr = img_bgr[cy0:cy1, cx0:cx1]

        h_px, w_px = img_bgr.shape[:2]
        ar = w_px / max(1, h_px)

        has_elem_bbox = bool(bbox and len(bbox) == 4)
        if has_elem_bbox:
            elem_w = (bbox[2] - bbox[0]) * 0.3528
            elem_h = (bbox[3] - bbox[1]) * 0.3528
            if getattr(elem, "width_mm", None) and getattr(elem, "height_mm", None):
                elem_w = getattr(elem, "width_mm")
                elem_h = getattr(elem, "height_mm")
            max_target_w = min(usable_width, max(15.0, elem_w))
            max_target_h = min(usable_height, max(15.0, elem_h))
        else:
            max_target_w = min(usable_width, 140.0)
            max_target_h = min(usable_height, 65.0)

        if ar >= 1.0:
            target_w = max_target_w
            target_h = target_w / ar
            if target_h > max_target_h:
                target_h = max_target_h
                target_w = target_h * ar
        else:
            target_h = max_target_h
            target_w = target_h * ar
            if target_w > max_target_w:
                target_w = max_target_w
                target_h = target_w / ar

        mode = options.diagram_vector_mode if is_diagram else options.image_vector_mode

        try:
            vec_config = VectorizationConfig(
                mode=mode,
                dpi=96.0,
                fit_mode="contain",
                bed_width_mm=usable_width,
                bed_height_mm=usable_height,
                min_component_area_px=2 if is_diagram else 6,
                max_spur_length_mm=0.5,
                rdp_epsilon_mm=0.08,
            )
            vectorizer = ImageVectorizer(vec_config)
            vec_res = vectorizer.vectorize(img_bgr)

            orig_w = vec_res.bounds.x_max - vec_res.bounds.x_min
            orig_h = vec_res.bounds.y_max - vec_res.bounds.y_min

            if orig_w > 0 and orig_h > 0 and vec_res.strokes:
                scale_x = target_w / orig_w
                scale_y = target_h / orig_h
                scale = min(scale_x, scale_y)
                center_x = start_x if has_elem_bbox else (start_x + (usable_width - (orig_w * scale)) / 2.0)

                for stroke in vec_res.strokes:
                    trans_stroke: List[Tuple[float, float]] = []
                    for px, py in stroke:
                        nx = round((px - vec_res.bounds.x_min) * scale + center_x, 3)
                        ny = round((py - vec_res.bounds.y_min) * scale + start_y, 3)
                        trans_stroke.append((nx, ny))
                    if trans_stroke:
                        all_img_strokes.append(trans_stroke)

                next_y = start_y + (orig_h * scale) + 2.0
            else:
                next_y = start_y + target_h + 2.0

        except Exception as e:
            warnings.append(f"Image vectorization failed on '{img_file.name}': {e}")
            next_y = start_y + 10.0

        # Render explicit user caption (never render internal debug description!)
        caption = getattr(elem, "caption", None)
        if (
            caption
            and not caption.startswith("Technical Diagram")
            and not caption.startswith("Embedded Photograph")
            and not caption.startswith("Embedded Image")
        ):
            clean_cap = OcrService.restore_word_spaces(str(caption))
            cap_wrapper = BoundaryClampedWordWrapper(font_family="hershey_serif")
            cap_strokes, cap_next_y = self._render_text_block(
                text=clean_cap,
                start_x=start_x + 5.0,
                start_y=next_y,
                usable_width=usable_width - 10.0,
                font_size_mm=round(options.style.font_size_mm * 0.8, 2),
                line_spacing_mm=round(options.style.font_size_mm * 1.2, 2),
                wrapper=cap_wrapper,
                layout=PageLayoutConfig(page_width_mm=start_x + usable_width, page_height_mm=next_y + 100.0),
                options=options,
            )
            all_img_strokes.extend(cap_strokes)
            next_y = cap_next_y + 2.0

        return all_img_strokes, next_y

    def _resolve_image_path(self, doc_id: str, file_path_str: str) -> Optional[Path]:
        """
        Locates the physical image file across known storage and workspace locations.
        """
        if not file_path_str:
            return None

        p = Path(file_path_str)
        if p.is_absolute() and p.exists():
            return p

        doc_dir = STORAGE_DIR / "documents" / doc_id
        assets_dir = doc_dir / "assets"

        candidates = [
            assets_dir / p.name,
            doc_dir / p.name,
            WORKSPACE_DIR / file_path_str,
            Path(__file__).resolve().parent.parent / "assets" / "samples" / p.name,
            WORKSPACE_DIR / "tests" / "unit" / "fixtures" / p.name,
        ]

        for cand in candidates:
            if cand.exists():
                return cand

        return None

    def _enforce_bed_limits(
        self,
        strokes: List[List[Tuple[float, float]]],
        machine: MachineSettings,
        layout: PageLayoutConfig,
        warnings: List[str],
    ) -> Tuple[List[List[Tuple[float, float]]], BoundingBox]:
        """
        Guarantees that 100% of generated strokes reside strictly within
        the physical CNC plotter bed (0 <= X <= work_area_x_max, 0 <= Y <= work_area_y_max).
        """
        if not strokes:
            return [], BoundingBox(
                x_min=layout.margin_left_mm,
                y_min=layout.margin_top_mm,
                x_max=layout.margin_left_mm,
                y_max=layout.margin_top_mm,
            )

        x_min = float("inf")
        x_max = float("-inf")
        y_min = float("inf")
        y_max = float("-inf")
        for s in strokes:
            for px, py in s:
                if px < x_min: x_min = px
                if px > x_max: x_max = px
                if py < y_min: y_min = py
                if py > y_max: y_max = py

        max_bed_x = machine.work_area_x_max
        max_bed_y = machine.work_area_y_max

        # Check if coordinates exceed bed dimensions
        if x_max > max_bed_x or y_max > max_bed_y or x_min < 0.0 or y_min < 0.0:
            span_x = max(1.0, x_max - max(0.0, x_min))
            span_y = max(1.0, y_max - max(0.0, y_min))
            avail_w = max_bed_x - layout.margin_left_mm - 5.0
            avail_h = max_bed_y - layout.margin_top_mm - 5.0
            scale_x = avail_w / span_x
            scale_y = avail_h / span_y
            global_scale = min(1.0, scale_x, scale_y)

            if global_scale < 0.999:
                base_x = max(0.0, x_min)
                base_y = max(0.0, y_min)
                m_left = layout.margin_left_mm
                m_top = layout.margin_top_mm
                scaled_strokes = []
                for s in strokes:
                    scaled_s = []
                    for px, py in s:
                        sx = round((px - base_x) * global_scale + m_left, 3)
                        sy = round((py - base_y) * global_scale + m_top, 3)
                        scaled_s.append((sx, sy))
                    if scaled_s:
                        scaled_strokes.append(scaled_s)

                warnings.append(
                    f"Document geometry uniformly scaled by {global_scale:.2f} to fit strictly "
                    f"within the machine work area ({max_bed_x:.1f}x{max_bed_y:.1f} mm)."
                )
                strokes = scaled_strokes

        # Final safety clamp and single-pass bounds calculation
        clamped_strokes = []
        bx_min = float("inf")
        bx_max = float("-inf")
        by_min = float("inf")
        by_max = float("-inf")

        for s in strokes:
            clamped_s = []
            for px, py in s:
                cx = round(max(0.0, min(px, max_bed_x)), 3)
                cy = round(max(0.0, min(py, max_bed_y)), 3)
                if cx < bx_min: bx_min = cx
                if cx > bx_max: bx_max = cx
                if cy < by_min: by_min = cy
                if cy > by_max: by_max = cy
                clamped_s.append((cx, cy))
            if len(clamped_s) >= 2:
                clamped_strokes.append(clamped_s)

        if not clamped_strokes or bx_min == float("inf"):
            bx_min, by_min, bx_max, by_max = 0.0, 0.0, 0.0, 0.0

        final_box = BoundingBox(
            x_min=round(bx_min, 3),
            y_min=round(by_min, 3),
            x_max=round(bx_max, 3),
            y_max=round(by_max, 3),
        )

        return clamped_strokes, final_box
