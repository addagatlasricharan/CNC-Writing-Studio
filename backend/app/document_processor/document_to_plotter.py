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
from app.renderer.hershey_data import FONTS
from app.renderer.stroke_engine import StrokeEngine
from app.svg_generator.svg_service import SVGService
from app.gcode_generator.gcode_service import GCodeService
from app.simulator.toolpath_simulator import ToolpathSimulator
from app.document_processor.vectorizer import ImageVectorizer, VectorizationConfig
from app.document_processor.ocr_helper import OcrService
from app.document_processor.hybrid_region_vectorizer import HybridCropPlan, HybridRegionVectorizer

logger = logging.getLogger(__name__)


PT_TO_MM: float = 25.4 / 72.0

# Process-local bounded cache for normalized vector strokes of extracted raster assets
# Keyed by (resolved_path, mtime_ns, mode, is_inline) -> {"strokes": [...], "w": float, "h": float}
_IMAGE_STROKE_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_IMAGE_CACHE_MAX_ITEMS = 64


class DocumentToPlotterOptions(BaseModel):
    """
    Options controlling document conversion to plotter vector geometry.
    """
    page_number: int = Field(default=1, ge=1, description="1-based page number to convert and plot")
    target_layout: Optional[PageLayoutConfig] = None
    font_family: Optional[str] = Field(default=None, description="Optional top-level font override (maps hershey_sans -> hershey_simplex)")
    style: StrokeStyle = Field(default_factory=StrokeStyle)
    humanize: HumanizeConfig = Field(default_factory=lambda: HumanizeConfig(enabled=False))
    machine: MachineSettings = Field(default_factory=MachineSettings)
    svg: SVGGenerationOptions = Field(default_factory=SVGGenerationOptions)
    auto_fit_bed: bool = Field(default=True, description="Scale/orient to guarantee fitting within CNC bed limits")
    diagram_vector_mode: Literal["centerline", "outline"] = Field(default="centerline")
    image_vector_mode: Literal["centerline", "outline"] = Field(default="outline")
    vectorizer_quality: Literal["standard", "high", "extra_high"] = Field(
        default="extra_high",
        description="Universal Image Vectorizer precision tier ('extra_high' recommended for diagrams, charts, tables & images)",
    )
    gateway_mode: Literal["native", "hybrid_crop"] = Field(
        default="native",
        description="DocEngine->Plotter gateway strategy: 'native' fast vector/text or 'hybrid_crop' (ImageVectorizer for diagram/chart crops)",
    )
    pdf_path_override: Optional[str] = Field(
        default=None,
        description="Optional raw PDF path override for plug-and-play hybrid crop vectorization",
    )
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

        # Image-only source: bbox coordinates are in pixels (assuming 96 DPI -> 0.264 mm/px).
        # Note: scanned PDFs store OCR bboxes already scaled to 72 DPI PDF points in PdfParser.
        if source_type == "image":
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

                # If diagram was already cleaned of text, is a native PDF vector overlay ('VEC_...'),
                # or is a tiny inline symbol icon, do not suppress text or let text suppress it.
                fig_diag_id = str(getattr(elem, "diagram_id", getattr(elem, "image_id", "")))
                is_text_clean = bool(
                    getattr(elem, "vector_strokes", None)
                    or fig_diag_id.startswith("VEC_")
                    or getattr(elem, "is_inline_symbol", False)
                    or "clean" in getattr(elem, "file_path", "")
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
        is_scanned = bool(getattr(page, "has_scanned_content", False) or source_type == "image")
        src_w = page.width_mm if page.width_mm > 10.0 else 210.0
        src_h = page.height_mm if page.height_mm > 10.0 else 297.0
        machine = opts.machine

        # Normalize optional legacy font_family aliases ("hershey_sans" -> "hershey_simplex")
        eff_font = opts.font_family or opts.style.font_family
        if eff_font == "hershey_sans":
            eff_font = "hershey_simplex"
        if eff_font in FONTS and eff_font != opts.style.font_family:
            opts.style.font_family = eff_font

        bed_w = machine.work_area_x_max
        bed_h = machine.work_area_y_max

        has_explicit_layout = opts.target_layout is not None
        if has_explicit_layout:
            layout = opts.target_layout
            # Respect explicit fixed sheet size (e.g. A4 210x297 mm in Plotter Studio)
            # without vertically crushing content down to 220 mm.
            target_w = layout.page_width_mm
            target_h = layout.page_height_mm
            layout = PageLayoutConfig(
                page_width_mm=target_w,
                page_height_mm=target_h,
                margin_top_mm=layout.margin_top_mm,
                margin_bottom_mm=layout.margin_bottom_mm,
                margin_left_mm=layout.margin_left_mm,
                margin_right_mm=layout.margin_right_mm,
            )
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

        # 2. Compute Global Scale and Affine Translation
        is_spatial_source = source_type in ("pdf", "image")
        if is_spatial_source:
            # Source coordinates already contain the document's own page margins in (src_w x src_h).
            # Fit the whole page frame cleanly into target_w x target_h preserving gaps & indentations.
            global_scale = min(target_w / max(1.0, src_w), target_h / max(1.0, src_h))
            offset_x = (target_w - (src_w * global_scale)) / 2.0
            offset_y = (target_h - (src_h * global_scale)) / 2.0
        elif opts.auto_fit_bed or has_explicit_layout:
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

        # Exact 2D positioning without monotone flow pushing down side-by-side/inline elements
        preserve_exact_2d = is_spatial_source and not is_scanned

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

        # Optional Plug-and-Play Hybrid Crop ImageVectorizer stage for diagram/chart/image areas
        hybrid_plan = HybridCropPlan(enabled=False)
        if getattr(opts, "gateway_mode", "native") == "hybrid_crop":
            pdf_override = Path(opts.pdf_path_override) if opts.pdf_path_override else None
            hybrid_plan = HybridRegionVectorizer().prepare_plan(
                page=page,
                doc_id=doc_id,
                source_type=source_type,
                clean_elements=clean_elements,
                global_scale=global_scale,
                offset_x=offset_x,
                offset_y=offset_y,
                diagram_vector_mode=opts.diagram_vector_mode,
                image_vector_mode=opts.image_vector_mode,
                pdf_path_override=pdf_override,
            )

        # 4. Render Elements
        for elem, bbox_mm in elements_with_bbox:
            elem_type = getattr(elem, "type", "paragraph")
            if hybrid_plan.should_skip_element(elem, elem_type):
                if elem_type == "diagram":
                    element_counts["diagrams"] += 1
                elif elem_type == "image":
                    element_counts["images"] += 1
                continue

            # --- A. Headings ---
            if elem_type == "heading":
                element_counts["headings"] += 1
                raw_text = getattr(elem, "content", "").strip()
                if not raw_text:
                    continue
                orig_pos_lines = getattr(elem, "positioned_lines", None)
                if orig_pos_lines and not is_scanned:
                    pos_lines = hybrid_plan.filter_positioned_lines(orig_pos_lines)
                    if pos_lines:
                        h_strokes, next_y = self._render_positioned_lines(
                            pos_lines=pos_lines,
                            global_scale=global_scale,
                            offset_x=offset_x,
                            offset_y=offset_y,
                            options=opts,
                            layout=layout,
                            is_heading=True,
                        )
                        all_strokes.extend(h_strokes)
                        current_flow_y = max(current_flow_y, next_y + 2.0)
                    continue

                clean_text = OcrService.restore_word_spaces(raw_text) if is_scanned else raw_text
                level = getattr(elem, "level", 1)
                h_scale = {1: 1.45, 2: 1.25, 3: 1.12}.get(level, 1.05)

                if use_2d_layout and bbox_mm:
                    bx0, by0, bx1, by1 = bbox_mm
                    tgt_x = bx0 * global_scale + offset_x
                    raw_y = by0 * global_scale + offset_y
                    tgt_y = raw_y if preserve_exact_2d else max(raw_y, current_flow_y)
                    tgt_w = max(10.0, (bx1 - bx0) * global_scale)
                    tgt_h = (by1 - by0) * global_scale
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
                orig_pos_lines = getattr(elem, "positioned_lines", None)
                if orig_pos_lines and not is_scanned:
                    pos_lines = hybrid_plan.filter_positioned_lines(orig_pos_lines)
                    if pos_lines:
                        p_strokes, next_y = self._render_positioned_lines(
                            pos_lines=pos_lines,
                            global_scale=global_scale,
                            offset_x=offset_x,
                            offset_y=offset_y,
                            options=opts,
                            layout=layout,
                            is_heading=False,
                        )
                        all_strokes.extend(p_strokes)
                        current_flow_y = max(current_flow_y, next_y + 1.5)
                    continue

                clean_text = OcrService.restore_word_spaces(raw_text) if is_scanned else raw_text

                if use_2d_layout and bbox_mm:
                    bx0, by0, bx1, by1 = bbox_mm
                    tgt_x = bx0 * global_scale + offset_x
                    raw_y = by0 * global_scale + offset_y
                    tgt_y = raw_y if preserve_exact_2d else max(raw_y, current_flow_y)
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
                orig_pos_lines = getattr(elem, "positioned_lines", None)
                if orig_pos_lines and not is_scanned:
                    pos_lines = hybrid_plan.filter_positioned_lines(orig_pos_lines)
                    if pos_lines:
                        l_strokes, next_y = self._render_positioned_lines(
                            pos_lines=pos_lines,
                            global_scale=global_scale,
                            offset_x=offset_x,
                            offset_y=offset_y,
                            options=opts,
                            layout=layout,
                            is_heading=False,
                        )
                        all_strokes.extend(l_strokes)
                        current_flow_y = max(current_flow_y, next_y + 2.0)
                    continue

                list_type = getattr(elem, "list_type", "bullet")
                items = getattr(elem, "items", [])
                indent_mm = 5.0

                start_x = margin_l
                start_y = current_flow_y
                if use_2d_layout and bbox_mm:
                    bx0, by0, bx1, _ = bbox_mm
                    start_x = bx0 * global_scale + offset_x
                    raw_y = by0 * global_scale + offset_y
                    start_y = raw_y if preserve_exact_2d else max(raw_y, current_flow_y)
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
                        tgt_y = raw_y if preserve_exact_2d else max(raw_y, current_flow_y)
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
                    tbl_y = raw_y if preserve_exact_2d else max(raw_y, current_flow_y)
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
                    global_scale=global_scale,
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

                # Always use native vector_strokes when no external raster file exists or mode matches
                pre_strokes = getattr(elem, "vector_strokes", None)
                pre_mode = getattr(elem, "vectorization_mode", None)
                has_raster_file = bool(getattr(elem, "file_path", ""))
                target_mode = opts.diagram_vector_mode if is_diagram else opts.image_vector_mode
                use_pre_strokes = bool(
                    pre_strokes and len(pre_strokes) > 0 and (
                        not has_raster_file or pre_mode is None or pre_mode == target_mode
                    )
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
                    diag_id = str(getattr(elem, "diagram_id", ""))
                    if "Card Border" not in desc and "Page Frame" not in desc and not diag_id.startswith("VEC_FRAME"):
                        if max_stroke_y > current_flow_y:
                            current_flow_y = max_stroke_y + 4.0
                else:
                    # Vectorize image asset
                    if use_2d_layout and bbox_mm:
                        bx0, by0, bx1, by1 = bbox_mm
                        img_x = bx0 * global_scale + offset_x
                        raw_y = by0 * global_scale + offset_y
                        img_y = raw_y if preserve_exact_2d else max(raw_y, current_flow_y)
                        is_inline = bool(getattr(elem, "is_inline_symbol", False))
                        min_dim = 1.5 if is_inline else 4.0
                        img_w = max(min_dim, (bx1 - bx0) * global_scale)
                        img_h = max(min_dim, (by1 - by0) * global_scale)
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
                    if not getattr(elem, "is_inline_symbol", False):
                        current_flow_y = max(current_flow_y, next_y + 4.0)

        if hybrid_plan.enabled and hybrid_plan.strokes_mm:
            all_strokes.extend(hybrid_plan.strokes_mm)
            hm = hybrid_plan.metrics
            warnings.append(
                f"Hybrid crop vectorized {hm.get('crop_regions', 0)} region(s) "
                f"({hm.get('crop_area_pct', 0.0):.1f}% page area, "
                f"{hm.get('crop_strokes', 0)} strokes in {hm.get('hybrid_ms', 0.0):.0f} ms)."
            )

        # 5. Work-Area Safety and Bed Limit Clamping
        # Only scale-crush into physical CNC bed when no explicit sheet layout was specified
        # (preserves 210x297 A4 portrait fidelity in Plotter Studio while maintaining 300x220 safety when target_layout is omitted).
        keep_sheet_dimensions = has_explicit_layout and (not opts.auto_fit_bed or is_spatial_source)
        if keep_sheet_dimensions:
            all_strokes, final_bounds = self._clamp_to_layout_bounds(
                strokes=all_strokes,
                layout=layout,
            )
        else:
            all_strokes, final_bounds = self._enforce_bed_limits(
                strokes=all_strokes,
                machine=machine,
                layout=layout,
                warnings=warnings,
            )

        # Report any characters missing from the selected single-stroke font instead of silently drawing '?'
        font_dict = FONTS.get(eff_font, FONTS["hershey_simplex"])
        missing_chars = set()
        for el in page.elements:
            texts = []
            if hasattr(el, "content") and getattr(el, "content"):
                texts.append(str(getattr(el, "content")))
            if hasattr(el, "items") and getattr(el, "items"):
                texts.extend(str(it) for it in getattr(el, "items"))
            if hasattr(el, "headers") and getattr(el, "headers"):
                texts.extend(str(h) for h in getattr(el, "headers"))
            if hasattr(el, "rows") and getattr(el, "rows"):
                for r in getattr(el, "rows"):
                    texts.extend(str(c) for c in r)
            for t in texts:
                for ch in t:
                    if not ch.isspace() and ch.isprintable() and ch not in font_dict and ch not in {"“", "”", "‘", "’", "–", "—", "\u00a0"}:
                        missing_chars.add(ch)
        unsupported_glyphs = sorted(missing_chars)
        if unsupported_glyphs:
            sample_miss = "".join(unsupported_glyphs[:12])
            warnings.append(
                f"Font '{eff_font}' lacks {len(unsupported_glyphs)} character(s) ({sample_miss}); "
                "accented Latin letters are folded to base glyphs and others render as '?'."
            )

        rendered = RenderedStrokes(
            strokes=all_strokes,
            bounds=final_bounds,
            stroke_count=len(all_strokes),
            point_count=sum(len(s) for s in all_strokes),
            layout=layout,
            unsupported_glyphs=unsupported_glyphs,
        )

        # 6. Generate SVG, G-Code, and Simulation
        svg_out = self.svg_service.generate(rendered, opts.svg)

        gcode_input = rendered
        if (
            keep_sheet_dimensions
            and (final_bounds.y_max > machine.work_area_y_max or final_bounds.x_max > machine.work_area_x_max)
            and layout.page_height_mm <= machine.work_area_x_max
            and layout.page_width_mm <= machine.work_area_y_max
        ):
            gcode_input = self._rotate_rendered_for_bed(rendered)
            warnings.append(
                f"Portrait page ({layout.page_width_mm:.0f}x{layout.page_height_mm:.0f} mm) rotated 90° clockwise "
                f"for G-code validation on {machine.work_area_x_max:.0f}x{machine.work_area_y_max:.0f} mm bed."
            )

        gcode_out = self.gcode_service.validate_and_generate(
            gcode_input,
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

    def _render_positioned_lines(
        self,
        pos_lines: List[Any],
        global_scale: float,
        offset_x: float,
        offset_y: float,
        options: DocumentToPlotterOptions,
        layout: PageLayoutConfig,
        is_heading: bool = False,
    ) -> Tuple[List[List[Tuple[float, float]]], float]:
        """
        Renders native 2D positioned lines/spans at their exact mapped PDF baselines
        and X coordinates, preserving indentation, superscripts/subscripts, centered
        equations, and code blocks without line wrapping overflow.
        """
        out_strokes: List[List[Tuple[float, float]]] = []
        max_y = offset_y

        for pl in pos_lines:
            spans = getattr(pl, "spans", None)
            if not spans:
                pl_bbox = getattr(pl, "bbox", [0.0, 0.0, 20.0, 12.0])
                pl_text = str(getattr(pl, "text", "") or "").rstrip()
                if not pl_text.strip():
                    continue
                pl_sz = float(getattr(pl, "font_size_pt", None) or 11.0)
                pl_base = float(getattr(pl, "baseline_pt", None) or (pl_bbox[3] - pl_sz * 0.2))
                spans_to_draw = [{
                    "text": pl_text,
                    "x0_pt": float(pl_bbox[0]),
                    "x1_pt": float(pl_bbox[2]),
                    "baseline_pt": pl_base,
                    "font_size_pt": pl_sz,
                    "bold": bool(getattr(pl, "bold", False) or is_heading),
                }]
            else:
                spans_to_draw = [
                    {
                        "text": str(getattr(sp, "text", "") or "").rstrip(),
                        "x0_pt": float(sp.x0_pt),
                        "x1_pt": float(sp.x1_pt),
                        "baseline_pt": float(sp.baseline_pt),
                        "font_size_pt": float(getattr(sp, "font_size_pt", 11.0) or 11.0),
                        "bold": bool(getattr(sp, "bold", False) or is_heading),
                    }
                    for sp in spans
                ]

            for sp_idx, sp in enumerate(spans_to_draw):
                raw_txt = sp["text"].lstrip() if len(spans_to_draw) > 1 else sp["text"].strip()
                if not raw_txt:
                    continue

                sx_mm = sp["x0_pt"] * PT_TO_MM * global_scale + offset_x
                base_y_mm = sp["baseline_pt"] * PT_TO_MM * global_scale + offset_y
                span_w_mm = max(0.8, (sp["x1_pt"] - sp["x0_pt"]) * PT_TO_MM * global_scale)

                # If another span sits shortly to the right on the same line, prevent right-edge bleed
                max_avail_w = span_w_mm
                if sp_idx + 1 < len(spans_to_draw):
                    nxt = spans_to_draw[sp_idx + 1]
                    if abs(nxt["baseline_pt"] - sp["baseline_pt"]) <= 4.0 and nxt["x0_pt"] > sp["x0_pt"] + 1.0:
                        nxt_x_mm = nxt["x0_pt"] * PT_TO_MM * global_scale + offset_x
                        min_gap = max(0.55, min(1.2, nxt_x_mm - (sx_mm + span_w_mm) if (nxt_x_mm > sx_mm + span_w_mm) else 0.7))
                        max_avail_w = max(0.8, min(span_w_mm, nxt_x_mm - sx_mm - min_gap * 0.85))

                cap_ratio = 0.71 if sp["bold"] else 0.68
                cap_mm = max(1.35, min(6.5, sp["font_size_pt"] * PT_TO_MM * cap_ratio * global_scale))
                letter_sp = max(0.06, min(0.30, cap_mm * 0.08))
                word_sp = max(0.55, cap_mm * 0.42)

                content = ExtractedContent(
                    lines=[
                        ExtractedLine(
                            line_number=1,
                            text=raw_txt,
                            x_start_mm=sx_mm,
                            x_end_mm=sx_mm + span_w_mm + 20.0,
                            y_position_mm=base_y_mm,
                        )
                    ],
                    total_lines=1,
                    word_count=max(1, len(raw_txt.split())),
                    layout=layout,
                )
                rend_opts = RenderingOptions(
                    layout=layout,
                    style=StrokeStyle(
                        font_family=options.style.font_family,
                        font_size_mm=round(cap_mm, 3),
                        line_spacing_mm=round(cap_mm * 1.4, 3),
                        letter_spacing_mm=round(letter_sp, 3),
                        word_spacing_mm=round(word_sp, 3),
                    ),
                    humanize=options.humanize,
                )
                res = self.stroke_engine.render(content, rend_opts)
                if not res.strokes:
                    continue

                # Prevent right-edge overrun past sx_mm + max_avail_w so adjacent spans never collide
                if len(raw_txt) >= 2 and max_avail_w >= 2.0:
                    rx_max = max(pt[0] for st in res.strokes for pt in st)
                    actual_right_extent = rx_max - sx_mm
                    if actual_right_extent > max_avail_w and actual_right_extent > 0.5:
                        fit_x = max(0.68, max_avail_w / actual_right_extent)
                        for st in res.strokes:
                            out_strokes.append([
                                (round(sx_mm + (px - sx_mm) * fit_x, 3), py)
                                for px, py in st
                            ])
                    else:
                        out_strokes.extend(res.strokes)
                else:
                    out_strokes.extend(res.strokes)

                if base_y_mm > max_y:
                    max_y = base_y_mm

        return out_strokes, max_y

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
        global_scale: float = 1.0,
    ) -> Tuple[List[List[Tuple[float, float]]], float]:
        """
        Converts a table into vector border/grid lines and cell text strokes.
        Respects extracted PDF column widths and auto-fits font size to avoid mid-word splits.
        """
        headers = [str(h).strip() for h in (getattr(elem, "headers", []) or [])]
        rows = [
            [str(c).strip() for c in r]
            for r in (getattr(elem, "rows", []) or [])
        ]

        num_cols = max(len(headers), max((len(r) for r in rows), default=0))
        if num_cols == 0:
            return [], start_y

        col_widths_pt = getattr(elem, "col_widths_pt", None)
        if col_widths_pt and len(col_widths_pt) == num_cols and sum(col_widths_pt) > 0:
            raw_sum = sum(col_widths_pt)
            col_widths = [round((cw / raw_sum) * usable_width, 2) for cw in col_widths_pt]
        else:
            col_lens = [0] * num_cols
            for c in range(num_cols):
                h_len = len(headers[c]) if c < len(headers) else 0
                r_len = max((len(r[c]) if c < len(r) else 0 for r in rows), default=0)
                col_lens[c] = max(4, max(h_len, r_len))

            total_weight = sum(col_lens)
            col_widths = [(l / total_weight) * usable_width for l in col_lens]
            for i in range(num_cols):
                if col_widths[i] < 10.0:
                    col_widths[i] = 10.0

            scale_w = usable_width / sum(col_widths)
            col_widths = [round(w * scale_w, 2) for w in col_widths]

        cell_font_size = round(min(base_font_size * 0.72, 2.7), 2)
        pad_x = max(1.0, min(1.8, min(col_widths) * 0.14))
        pad_y = 1.3

        # Ensure longest single word per column fits without mid-word wrapping (e.g. "Raju", "Karthik", "marks")
        all_rows = ([headers] if headers else []) + rows
        for r in all_rows:
            for c in range(min(num_cols, len(r))):
                avail_c = max(3.5, col_widths[c] - (2.0 * pad_x))
                for word in str(r[c]).split():
                    w_mm = wrapper.measure_word_width(word, cell_font_size)
                    if w_mm > avail_c and w_mm > 0.1:
                        needed = round(cell_font_size * (avail_c / w_mm) * 0.94, 2)
                        cell_font_size = max(1.55, min(cell_font_size, needed))

        cell_line_spacing = round(cell_font_size * 1.35, 2)
        row_heights_pt = getattr(elem, "row_heights_pt", None)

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
                sub_l = PageLayoutConfig(
                    page_width_mm=col_x_positions[c] + col_widths[c] - pad_x + 0.5,
                    page_height_mm=cur_row_y + 100.0,
                    margin_left_mm=col_x_positions[c] + pad_x,
                    margin_right_mm=0.5,
                    margin_top_mm=cur_row_y + pad_y,
                    margin_bottom_mm=0.0,
                )
                wrapped_lines = wrapper.wrap(h_text, sub_l, cell_font_size, cell_line_spacing)
                header_cell_lines.append((wrapped_lines, sub_l))
                if len(wrapped_lines) > max_lines_in_row:
                    max_lines_in_row = len(wrapped_lines)

            pdf_row_h = (row_heights_pt[0] * PT_TO_MM * global_scale) if (row_heights_pt and len(row_heights_pt) >= 1) else 0.0
            row_h = max(4.6, pdf_row_h, max_lines_in_row * cell_line_spacing + (2 * pad_y))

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
                sub_l = PageLayoutConfig(
                    page_width_mm=col_x_positions[c] + col_widths[c] - pad_x + 0.5,
                    page_height_mm=cur_row_y + 100.0,
                    margin_left_mm=col_x_positions[c] + pad_x,
                    margin_right_mm=0.5,
                    margin_top_mm=cur_row_y + pad_y,
                    margin_bottom_mm=0.0,
                )
                wrapped_lines = wrapper.wrap(c_text, sub_l, cell_font_size, cell_line_spacing)
                row_cell_lines.append((wrapped_lines, sub_l))
                if len(wrapped_lines) > max_lines_in_row:
                    max_lines_in_row = len(wrapped_lines)

            h_idx = r_idx + (1 if headers else 0)
            pdf_row_h = (row_heights_pt[h_idx] * PT_TO_MM * global_scale) if (row_heights_pt and h_idx < len(row_heights_pt)) else 0.0
            row_h = max(4.2, pdf_row_h, max_lines_in_row * cell_line_spacing + (2 * pad_y))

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
            h_line_y = min(table_bottom_y, row_y_boundaries[1] + 0.4)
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
            or "diagram_intact" in img_file.name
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
        is_inline = bool(getattr(elem, "is_inline_symbol", False))
        if has_elem_bbox:
            elem_w = (bbox[2] - bbox[0]) * PT_TO_MM
            elem_h = (bbox[3] - bbox[1]) * PT_TO_MM
            if getattr(elem, "width_mm", None) and getattr(elem, "height_mm", None):
                elem_w = getattr(elem, "width_mm")
                elem_h = getattr(elem, "height_mm")
            floor_dim = 1.5 if (is_inline or max(elem_w, elem_h) <= 10.5) else 4.0
            max_target_w = min(usable_width, max(floor_dim, elem_w))
            max_target_h = min(usable_height, max(floor_dim, elem_h))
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
        quality_tier = getattr(options, "vectorizer_quality", "extra_high")
        if has_elem_bbox and not is_inline and max_target_w > 4.0:
            eff_dpi = float(max(96.0, min(600.0, (w_px * 25.4) / max_target_w)))
        else:
            eff_dpi = 200.0 if is_inline else 180.0

        try:
            mtime_ns = img_file.stat().st_mtime_ns
            cache_key = (
                str(img_file),
                mtime_ns,
                mode,
                quality_tier,
                round(eff_dpi, 1),
                is_inline,
                is_extracted_asset,
                tuple(bbox) if (bbox and not is_extracted_asset) else (),
            )
            cached = _IMAGE_STROKE_CACHE.get(cache_key)
            if cached is not None:
                raw_strokes = cached["strokes"]
                b_xmin, b_ymin = cached["xmin"], cached["ymin"]
                orig_w, orig_h = cached["orig_w"], cached["orig_h"]
                frame_w = cached["frame_w"]
                frame_h = cached["frame_h"]
            else:
                vec_config = VectorizationConfig(
                    mode=mode,
                    quality=quality_tier,
                    dpi=eff_dpi,
                    fit_mode="contain",
                    bed_width_mm=usable_width,
                    bed_height_mm=usable_height,
                    min_component_area_px=1 if (is_diagram or is_inline) else 4,
                    max_spur_length_mm=0.18 if is_inline else 0.22,
                    rdp_epsilon_mm=0.025,
                    bezier_epsilon_mm=0.025,
                )
                vectorizer = ImageVectorizer(vec_config)
                vec_res = vectorizer.vectorize(img_bgr)
                raw_strokes = vec_res.strokes
                b_xmin, b_ymin = vec_res.bounds.x_min, vec_res.bounds.y_min
                orig_w = vec_res.bounds.x_max - vec_res.bounds.x_min
                orig_h = vec_res.bounds.y_max - vec_res.bounds.y_min
                mm_per_px = (25.4 / eff_dpi) * vec_res.scale_factor
                frame_w = w_px * mm_per_px
                frame_h = h_px * mm_per_px

                if len(_IMAGE_STROKE_CACHE) >= _IMAGE_CACHE_MAX_ITEMS:
                    _IMAGE_STROKE_CACHE.pop(next(iter(_IMAGE_STROKE_CACHE)))
                _IMAGE_STROKE_CACHE[cache_key] = {
                    "strokes": raw_strokes,
                    "xmin": b_xmin,
                    "ymin": b_ymin,
                    "orig_w": orig_w,
                    "orig_h": orig_h,
                    "frame_w": frame_w,
                    "frame_h": frame_h,
                }

            if orig_w > 0 and orig_h > 0 and raw_strokes:
                if has_elem_bbox and not is_inline and frame_w > 0 and frame_h > 0:
                    scale_x = target_w / frame_w
                    scale_y = target_h / frame_h
                    scale = min(scale_x, scale_y)
                    ox = 0.0
                    oy = 0.0
                    center_x = start_x
                    drawn_h = frame_h * scale
                else:
                    scale_x = target_w / orig_w
                    scale_y = target_h / orig_h
                    scale = min(scale_x, scale_y)
                    ox = b_xmin
                    oy = b_ymin
                    center_x = start_x if has_elem_bbox else (start_x + (usable_width - (orig_w * scale)) / 2.0)
                    drawn_h = orig_h * scale

                for stroke in raw_strokes:
                    trans_stroke: List[Tuple[float, float]] = []
                    for px, py in stroke:
                        nx = round((px - ox) * scale + center_x, 3)
                        ny = round((py - oy) * scale + start_y, 3)
                        trans_stroke.append((nx, ny))
                    if trans_stroke:
                        all_img_strokes.append(trans_stroke)

                next_y = start_y + drawn_h + 2.0
            else:
                next_y = start_y + target_h + 2.0

        except Exception as e:
            warnings.append(f"Image vectorization failed on '{img_file.name}': {e}")
            next_y = start_y + 10.0

        # Skip caption rendering on tiny inline icons so headings don't get cluttered
        caption = None if is_inline else getattr(elem, "caption", None)
        if (
            caption
            and not caption.startswith("Technical Diagram")
            and not caption.startswith("Embedded Photograph")
            and not caption.startswith("Embedded Image")
            and not caption.startswith("Embedded Graphic")
        ):
            clean_cap = str(caption).strip()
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
            STORAGE_DIR / file_path_str,
            STORAGE_DIR.parent / file_path_str,
            Path(__file__).resolve().parent / "assets" / p.name,
            Path(__file__).resolve().parent.parent / "assets" / "samples" / p.name,
            WORKSPACE_DIR / "tests" / "unit" / "fixtures" / p.name,
        ]

        for cand in candidates:
            if cand.exists():
                return cand

        return None

    def _clamp_to_layout_bounds(
        self,
        strokes: List[List[Tuple[float, float]]],
        layout: PageLayoutConfig,
    ) -> Tuple[List[List[Tuple[float, float]]], BoundingBox]:
        """Clamps strokes strictly within the page layout sheet bounds (e.g., A4 210x297 mm)."""
        if not strokes:
            return [], BoundingBox(
                x_min=layout.margin_left_mm,
                y_min=layout.margin_top_mm,
                x_max=layout.margin_left_mm,
                y_max=layout.margin_top_mm,
            )
        clamped: List[List[Tuple[float, float]]] = []
        fx_min, fx_max = float("inf"), float("-inf")
        fy_min, fy_max = float("inf"), float("-inf")
        w, h = layout.page_width_mm, layout.page_height_mm
        for s in strokes:
            cs = [(round(max(0.0, min(w, px)), 3), round(max(0.0, min(h, py)), 3)) for px, py in s]
            if cs:
                clamped.append(cs)
                for cx, cy in cs:
                    if cx < fx_min: fx_min = cx
                    if cx > fx_max: fx_max = cx
                    if cy < fy_min: fy_min = cy
                    if cy > fy_max: fy_max = cy
        return clamped, BoundingBox(x_min=fx_min, y_min=fy_min, x_max=fx_max, y_max=fy_max)

    def _rotate_rendered_for_bed(self, rendered: RenderedStrokes) -> RenderedStrokes:
        """Rotates portrait page strokes 90° clockwise to fit landscape plotter beds."""
        pw = rendered.layout.page_width_mm
        ph = rendered.layout.page_height_mm
        rot_strokes: List[List[Tuple[float, float]]] = []
        rx_min, rx_max = float("inf"), float("-inf")
        ry_min, ry_max = float("inf"), float("-inf")
        for s in rendered.strokes:
            rs = [(round(py, 3), round(max(0.0, pw - px), 3)) for px, py in s]
            if rs:
                rot_strokes.append(rs)
                for rx, ry in rs:
                    if rx < rx_min: rx_min = rx
                    if rx > rx_max: rx_max = rx
                    if ry < ry_min: ry_min = ry
                    if ry > ry_max: ry_max = ry
        if not rot_strokes:
            rx_min = rx_max = ry_min = ry_max = 0.0
        rot_layout = PageLayoutConfig(
            page_width_mm=ph,
            page_height_mm=pw,
            margin_top_mm=rendered.layout.margin_left_mm,
            margin_bottom_mm=rendered.layout.margin_right_mm,
            margin_left_mm=rendered.layout.margin_top_mm,
            margin_right_mm=rendered.layout.margin_bottom_mm,
        )
        return RenderedStrokes(
            strokes=rot_strokes,
            bounds=BoundingBox(x_min=rx_min, y_min=ry_min, x_max=rx_max, y_max=ry_max),
            stroke_count=len(rot_strokes),
            point_count=rendered.point_count,
            layout=rot_layout,
        )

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
