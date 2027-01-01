import fitz  # PyMuPDF
import re
import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

from app.models.document_schemas import (
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    ListElement,
    TableElement,
    ImageElement,
    DiagramElement,
    PositionedSpan,
    PositionedLine,
    TextFormatting,
    TextRun,
    DocumentElement,
)
from app.document_processor.ocr_helper import OcrService
from app.document_processor.pdf_vector_utils import (
    PT_TO_MM,
    clean_and_split_tables,
    extract_pdf_vector_diagrams,
    extract_positioned_lines_from_raw_block,
    synthesize_matrix_bracket_strokes,
)

logger = logging.getLogger(__name__)

class PdfParser:
    """
    Extracts text, headings, lists, tables, layout boundaries, and images from PDF documents
    using PyMuPDF, preserving multi-column reading order and running OCR on scanned pages.
    """

    BULLET_REGEX = re.compile(r"^[\*\-\+•◦▪▫–—\u2022\u2023\u25E6\u2043\u2219\uf0b7\uf076\uf0a7\u25c6\u2756\u25aa\u25ab]\s*(.+)$")
    NUMBERED_REGEX = re.compile(r"^(\d{1,3}[\.\)]|\(\d{1,3}\))\s+(.+)$")

    def __init__(self):
        pass

    def _sort_reading_order(
        self, items: List[Tuple[List[float], DocumentElement]], page_width: float, page_height: float
    ) -> List[DocumentElement]:
        """
        Sorts page elements preserving true reading order using recursive XY-cut
        over arbitrary 1, 2, 3, or asymmetric N-column layouts.
        """
        if not items:
            return []

        frame_items = [it for it in items if getattr(it[1], "diagram_id", "").startswith("VEC_FRAME")]
        body_items = [it for it in items if not getattr(it[1], "diagram_id", "").startswith("VEC_FRAME")]

        def _xy_cut(group: List[Tuple[List[float], DocumentElement]]) -> List[Tuple[List[float], DocumentElement]]:
            if len(group) <= 1:
                return group

            g_min_x = min(it[0][0] for it in group)
            g_max_x = max(it[0][2] for it in group)
            g_w = max(1.0, g_max_x - g_min_x)

            # 1. Split horizontally around full-width elements (titles, wide tables, rules)
            dividers = [it for it in group if (it[0][2] - it[0][0]) > max(page_width * 0.65, g_w * 0.72)]
            if dividers and len(dividers) < len(group):
                dividers.sort(key=lambda it: (it[0][1], it[0][0]))
                rem = [it for it in group if it not in dividers]
                out: List[Tuple[List[float], DocumentElement]] = []
                for d in dividers:
                    above = [it for it in rem if it[0][1] < d[0][1]]
                    rem = [it for it in rem if it not in above]
                    if above:
                        out.extend(_xy_cut(above))
                    out.append(d)
                if rem:
                    out.extend(_xy_cut(rem))
                return out

            # 2. Find vertical white-space gutters (handles 2, 3, N columns & asymmetric sidebars)
            xs = sorted({it[0][0] for it in group} | {it[0][2] for it in group})
            best_split = None
            for i in range(len(xs) - 1):
                gap_w = xs[i + 1] - xs[i]
                if gap_w < 10.0:
                    continue
                x_mid = 0.5 * (xs[i] + xs[i + 1])
                if any(it[0][0] < x_mid < it[0][2] for it in group):
                    continue
                left = [it for it in group if it[0][2] <= x_mid]
                right = [it for it in group if it[0][0] >= x_mid]
                if left and right:
                    l_y0, l_y1 = min(it[0][1] for it in left), max(it[0][3] for it in left)
                    r_y0, r_y1 = min(it[0][1] for it in right), max(it[0][3] for it in right)
                    if (min(l_y1, r_y1) - max(l_y0, r_y0)) > 8.0:
                        if best_split is None or gap_w > best_split[0]:
                            best_split = (gap_w, left, right)

            if best_split is not None:
                _, left, right = best_split
                return _xy_cut(left) + _xy_cut(right)

            return sorted(group, key=lambda it: (round(it[0][1], 1), it[0][0]))

        return [it[1] for it in frame_items] + [it[1] for it in _xy_cut(body_items)]

    def parse(
        self,
        file_path: Path,
        assets_dir: Path,
        ocr_mode: str = "auto",
        page_indices: Optional[List[int]] = None,
        max_pages: Optional[int] = None,
    ) -> List[DocumentPage]:
        assets_dir.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(file_path)
        total_pdf_pages = len(doc)
        pages: List[DocumentPage] = []
        prev_page_last_table: Optional[TableElement] = None
        table_counter = 1

        for page_idx, page in enumerate(doc):
            if page_indices is not None and page_idx not in page_indices:
                continue
            if max_pages is not None and len(pages) >= max_pages:
                break
            page_num = page_idx + 1
            rect = page.rect
            width_pt = rect.width
            height_pt = rect.height
            width_mm = round(width_pt * 25.4 / 72.0, 1)
            height_mm = round(height_pt * 25.4 / 72.0, 1)

            # Store elements with their bounding boxes: List of (bbox, element)
            positioned_elements: List[Tuple[List[float], DocumentElement]] = []
            page_chars = 0

            # Extract rawdict once per page for accurate table recovery, positioned math/code lines & spans
            raw_text_page = page.get_text("rawdict")
            raw_blocks = raw_text_page.get("blocks", [])

            # 1. Extract Tables with PyMuPDF find_tables() + multi-table splitting & clean span recovery
            table_bboxes: List[Tuple[float, float, float, float]] = []
            current_page_tables: List[TableElement] = []

            try:
                page_drawings = page.get_drawings() or []
                tables = page.find_tables()
                if tables and tables.tables:
                    split_tables = clean_and_split_tables(tables.tables, raw_blocks, page_drawings=page_drawings)
                    # Detect full-page/multi-column vector table grid enclosing a partial borderless table (e.g. shapes-in-table column)
                    grid_xs0, grid_xs1 = [], []
                    for _d in page_drawings:
                        _r = _d.get("rect")
                        if _r and 40.0 < _r.x0 < width_pt - 40.0 and ((_r.height > 20.0 and _r.width < 6.0) or (_r.width > 120.0 and _r.height < 6.0)):
                            grid_xs0.append(float(_r.x0))
                            grid_xs1.append(float(_r.x1))
                    for tbl_data in split_tables:
                        clean_headers = tbl_data["headers"]
                        clean_rows = tbl_data["rows"]
                        bbox = tbl_data["bbox"]
                        if grid_xs0 and (min(grid_xs0) < bbox[0] - 20.0 and max(grid_xs1) > bbox[2] + 60.0):
                            # Partial borderless detection inside a wider native vector grid with graphic column -> preserve vector grid + positioned text
                            continue
                        if any(clean_headers) or any(any(r) for r in clean_rows):
                            table_bboxes.append(tuple(bbox))
                            tbl_elem = TableElement(
                                type="table",
                                table_id=f"TBL_{table_counter}",
                                headers=clean_headers,
                                rows=clean_rows,
                                bbox=bbox,
                                col_widths_pt=tbl_data.get("col_widths_pt"),
                                row_heights_pt=tbl_data.get("row_heights_pt"),
                            )

                            # Check continuation from previous page table:
                            # require matching column count, overlapping horizontal span, AND either
                            # repeated headers (>=0.5 overlap) or non-header data row continuation.
                            if prev_page_last_table is not None and prev_page_last_table.bbox:
                                pb = prev_page_last_table.bbox
                                geom_ok = (
                                    pb[3] > height_pt * 0.60
                                    and bbox[1] < height_pt * 0.40
                                    and len(prev_page_last_table.headers) == len(clean_headers)
                                    and len(clean_headers) > 0
                                )
                                x_overlap = min(pb[2], bbox[2]) - max(pb[0], bbox[0])
                                span_w = max(1.0, max(pb[2] - pb[0], bbox[2] - bbox[0]))
                                aligned_x = (x_overlap / span_w) >= 0.70
                                if geom_ok and aligned_x:
                                    prev_h = [h.strip().lower() for h in prev_page_last_table.headers]
                                    cur_h = [h.strip().lower() for h in clean_headers]
                                    hdr_matches = sum(1 for a, b in zip(prev_h, cur_h) if a and a == b)
                                    hdr_sim = hdr_matches / max(1, len(prev_h))
                                    looks_like_data = any(any(ch.isdigit() for ch in c) for c in cur_h)
                                    if hdr_sim >= 0.50 or looks_like_data:
                                        prev_page_last_table.continues_on_next_page = True
                                        tbl_elem.continued_from_previous_page = True
                                        tbl_elem.table_id = prev_page_last_table.table_id

                            current_page_tables.append(tbl_elem)
                            positioned_elements.append((bbox, tbl_elem))
                            table_counter += 1
            except Exception as e:
                logger.warning(f"Error detecting tables on page {page_num}: {e}")

            if current_page_tables:
                prev_page_last_table = current_page_tables[-1]
            else:
                prev_page_last_table = None

            # 2. Extract Embedded Images
            image_list = page.get_images(full=True)
            for img_idx, img_info in enumerate(image_list):
                try:
                    xref = img_info[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    img_filename = f"pdf_p{page_num}_img{img_idx+1}.{image_ext}"
                    img_save_path = assets_dir / img_filename
                    with open(img_save_path, "wb") as f:
                        f.write(image_bytes)

                    try:
                        from app.core.config import WORKSPACE_DIR
                        rel_path_str = img_save_path.relative_to(WORKSPACE_DIR).as_posix()
                    except ValueError:
                        try:
                            rel_path_str = img_save_path.relative_to(assets_dir.parent.parent.parent).as_posix()
                        except ValueError:
                            rel_path_str = img_save_path.as_posix()

                    nparr = np.frombuffer(image_bytes, np.uint8)
                    dec = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    non_white = 0.0
                    if dec is not None:
                        gray = cv2.cvtColor(dec, cv2.COLOR_BGR2GRAY)
                        non_white = float(np.mean(gray < 240))

                    img_rects = page.get_image_rects(xref)
                    rect_candidates = img_rects if img_rects else [None]
                    for r_idx, rect_obj in enumerate(rect_candidates):
                        if rect_obj is not None:
                            ibox = [float(rect_obj.x0), float(rect_obj.y0), float(rect_obj.x1), float(rect_obj.y1)]
                        else:
                            ibox = [50.0, 100.0, 50.0 + base_image.get("width", 100) * 0.75, 100.0 + base_image.get("height", 100) * 0.75]

                        img_w_pt = ibox[2] - ibox[0]
                        img_h_pt = ibox[3] - ibox[1]
                        if img_w_pt <= 0.5 or img_h_pt <= 0.5:
                            continue

                        covers_full_page = (img_w_pt >= 0.75 * width_pt and img_h_pt >= 0.75 * height_pt)
                        if covers_full_page and non_white < 0.05:
                            logger.debug(f"Skipping decorative slide border image on page {page_num}")
                            continue

                        is_diagram = bool(non_white > 0.01) if dec is not None else False
                        rect_w_mm = round(img_w_pt * PT_TO_MM, 2)
                        rect_h_mm = round(img_h_pt * PT_TO_MM, 2)
                        px_area = int(base_image.get("width", 0) or 0) * int(base_image.get("height", 0) or 0)
                        is_tiny_inline = (max(rect_w_mm, rect_h_mm) <= 10.5 and px_area <= 2500)

                        suffix = f"_{r_idx+1}" if len(rect_candidates) > 1 else ""
                        img_elem = ImageElement(
                            type="image",
                            image_id=f"IMG_P{page_num}_{img_idx+1}{suffix}",
                            file_path=rel_path_str,
                            width_mm=rect_w_mm,
                            height_mm=rect_h_mm,
                            is_diagram=is_diagram,
                            is_inline_symbol=is_tiny_inline,
                            caption=f"Embedded Image (Page {page_num})",
                            bbox=ibox,
                        )
                        positioned_elements.append((ibox, img_elem))
                except Exception as e:
                    logger.warning(f"Error extracting image {img_idx} on page {page_num}: {e}")

            # 3. Extract Text Blocks & Headings with true 2D coordinates and rawdict math/code runs
            page_bracket_pieces: List[Dict[str, Any]] = []
            blocks = raw_blocks

            for block in blocks:
                if block.get("type") == 0:  # Text block
                    bbox = list(block.get("bbox", [0, 0, 0, 0]))

                    pos_lines, br_pieces, dom_sz, _, _ = extract_positioned_lines_from_raw_block(block)
                    page_bracket_pieces.extend(br_pieces)
                    if not pos_lines:
                        continue

                    # Filter individual lines/spans falling inside ANY table bbox without discarding sibling text outside tables
                    if table_bboxes:
                        filtered_pls = []
                        for pl in pos_lines:
                            lxb = pl["bbox"]
                            lmx = 0.5 * (lxb[0] + lxb[2])
                            lmy = 0.5 * (lxb[1] + lxb[3])
                            in_any_tbl = any(
                                (tb[0] - 4.0 <= lmx <= tb[2] + 4.0) and (tb[1] - 4.0 <= lmy <= tb[3] + 4.0)
                                for tb in table_bboxes
                            )
                            if not in_any_tbl:
                                kept_spans = [
                                    sp for sp in (pl.get("spans") or [])
                                    if not any(
                                        (tb[0] - 4.0 <= 0.5 * (sp["x0_pt"] + sp["x1_pt"]) <= tb[2] + 4.0)
                                        and (tb[1] - 4.0 <= 0.5 * (sp["y0_pt"] + sp["y1_pt"]) <= tb[3] + 4.0)
                                        for tb in table_bboxes
                                    )
                                ]
                                if kept_spans:
                                    pl_copy = dict(pl)
                                    pl_copy["spans"] = kept_spans
                                    pl_copy["text"] = " ".join(sp["text"] for sp in kept_spans).strip()
                                    pl_copy["bbox"] = [
                                        round(min(sp["x0_pt"] for sp in kept_spans), 2),
                                        round(min(sp["y0_pt"] for sp in kept_spans), 2),
                                        round(max(sp["x1_pt"] for sp in kept_spans), 2),
                                        round(max(sp["y1_pt"] for sp in kept_spans), 2),
                                    ]
                                    filtered_pls.append(pl_copy)
                        pos_lines = filtered_pls
                        if not pos_lines:
                            continue

                    # Keep math brackets/operators/punctuation spans like "( )" in y(x) even without alnum
                    all_text_in_block = " ".join(pl["text"] for pl in pos_lines)
                    if not any(c.isalnum() or c in "=+-×÷≠≤≥≈√π∑∫()[]{}" for c in all_text_in_block):
                        continue

                    # Partition lines within the block: split out distinct bold headings, list items,
                    # and body paragraphs so mixed blocks do not drop or swallow surrounding text
                    sub_blocks = []
                    cur_kind = None
                    cur_pls: List[Dict[str, Any]] = []

                    for pl in pos_lines:
                        l_str = pl["text"].strip()
                        if not l_str:
                            continue
                        line_is_bold = bool(pl.get("bold", False))
                        is_b = bool(self.BULLET_REGEX.match(l_str))
                        nm = self.NUMBERED_REGEX.match(l_str)
                        is_n = False
                        if nm:
                            num_str = nm.group(1).strip("().")
                            if num_str.isdigit() and int(num_str) < 100:
                                is_n = True
                        # Bold section headings ending with ':' (e.g. "1. First Normal Form:") are headings, not list items
                        if is_n and line_is_bold and (l_str.endswith(":") or pl["bbox"][0] <= 76.0):
                            is_n = False

                        is_list = is_b or is_n
                        is_h = line_is_bold and len(l_str) < 90 and not l_str.endswith(".") and not is_list

                        if is_h:
                            kind = "heading"
                        elif is_list:
                            kind = "list"
                        else:
                            kind = "text"

                        if kind == "heading":
                            if cur_pls:
                                sub_blocks.append((cur_kind == "heading", cur_pls))
                                cur_pls = []
                            sub_blocks.append((True, [pl]))
                            cur_kind = None
                        elif kind == cur_kind:
                            cur_pls.append(pl)
                        else:
                            if cur_pls:
                                sub_blocks.append((cur_kind == "heading", cur_pls))
                            cur_pls = [pl]
                            cur_kind = kind

                    if cur_pls:
                        sub_blocks.append((cur_kind == "heading", cur_pls))

                    for is_heading_sub, sub_pls in sub_blocks:
                        block_lines = [pl["text"] for pl in sub_pls if pl["text"].strip()]
                        if not block_lines:
                            continue

                        runs: List[TextRun] = []
                        max_font_size = max(float(pl.get("font_size_pt") or 11.0) for pl in sub_pls)
                        is_bold = all(bool(pl.get("bold")) for pl in sub_pls) or is_heading_sub
                        dominant_font = None
                        for pl in sub_pls:
                            for sp in pl.get("spans", []):
                                sp_font = sp.get("font_name") or None
                                if not dominant_font and sp_font:
                                    dominant_font = sp_font
                                runs.append(
                                    TextRun(
                                        text=sp["text"],
                                        formatting=TextFormatting(
                                            bold=bool(sp.get("bold")),
                                            italic=bool(sp.get("italic")),
                                            font_name=sp_font,
                                            font_size_pt=round(float(sp.get("font_size_pt", 11.0)), 1),
                                        ),
                                    )
                                )

                        sb_x0 = min(pl["bbox"][0] for pl in sub_pls)
                        sb_y0 = min(pl["bbox"][1] for pl in sub_pls)
                        sb_x1 = max(pl["bbox"][2] for pl in sub_pls)
                        sb_y1 = max(pl["bbox"][3] for pl in sub_pls)
                        sb_bbox = [sb_x0, sb_y0, sb_x1, sb_y1]

                        schema_pls = [
                            PositionedLine(
                                text=pl["text"],
                                bbox=pl["bbox"],
                                baseline_pt=pl.get("baseline_pt"),
                                font_size_pt=pl.get("font_size_pt"),
                                bold=bool(pl.get("bold")),
                                spans=[
                                    PositionedSpan(**{k: v for k, v in sp.items() if k != "font_name"})
                                    for sp in pl["spans"]
                                ] if pl.get("spans") else None,
                            )
                            for pl in sub_pls
                        ]

                        full_block_text = "\n".join(block_lines).replace("\x00", "\ufffd").strip()
                        page_chars += len(full_block_text)

                        bullet_items = []
                        cur_bullet = None
                        for bl in block_lines:
                            bm = self.BULLET_REGEX.match(bl)
                            if bm:
                                if cur_bullet:
                                    bullet_items.append(cur_bullet)
                                cur_bullet = bm.group(1).strip()
                            elif cur_bullet is not None:
                                cur_bullet += " " + bl.strip()
                        if cur_bullet:
                            bullet_items.append(cur_bullet)

                        numbered_items = []
                        for bl in block_lines:
                            nm = self.NUMBERED_REGEX.match(bl)
                            if nm:
                                num_str = nm.group(1).strip("().")
                                if num_str.isdigit() and int(num_str) < 100:
                                    numbered_items.append(nm.group(2).strip())

                        if bullet_items and (
                            len(bullet_items) >= 2
                            or (len(bullet_items) == 1 and self.BULLET_REGEX.match(block_lines[0]))
                        ):
                            elem = ListElement(
                                type="list",
                                list_type="bullet",
                                items=bullet_items,
                                bbox=sb_bbox,
                                positioned_lines=schema_pls,
                            )
                            positioned_elements.append((sb_bbox, elem))
                            continue

                        if len(numbered_items) >= 2:
                            elem = ListElement(
                                type="list",
                                list_type="numbered",
                                items=numbered_items,
                                bbox=sb_bbox,
                                positioned_lines=schema_pls,
                            )
                            positioned_elements.append((sb_bbox, elem))
                            continue

                        is_heading = is_heading_sub or (
                            not self.BULLET_REGEX.match(block_lines[0])
                            and not self.NUMBERED_REGEX.match(block_lines[0])
                            and (
                                max_font_size >= 14.5
                                or (
                                    max_font_size >= 11.5
                                    and is_bold
                                    and len(full_block_text) < 100
                                    and not full_block_text.endswith(".")
                                )
                            )
                        )

                        if is_heading:
                            level = 1 if max_font_size >= 17.0 else (2 if max_font_size >= 13.5 else 3)
                            elem = HeadingElement(
                                type="heading",
                                content=full_block_text,
                                level=level,
                                formatting=TextFormatting(
                                    bold=is_bold,
                                    font_name=dominant_font,
                                    font_size_pt=round(max_font_size, 1),
                                ),
                                runs=runs if runs else None,
                                bbox=sb_bbox,
                                positioned_lines=schema_pls,
                            )
                            positioned_elements.append((sb_bbox, elem))
                        else:
                            elem = ParagraphElement(
                                type="paragraph",
                                content=full_block_text,
                                formatting=TextFormatting(
                                    bold=is_bold,
                                    font_name=dominant_font,
                                    font_size_pt=round(max_font_size, 1) if max_font_size > 0 else None,
                                ),
                                runs=runs if runs else None,
                                bbox=sb_bbox,
                                positioned_lines=schema_pls,
                            )
                            positioned_elements.append((sb_bbox, elem))

            # Merge indented continuation lines into preceding bullet item & join same-line split headings
            merged_elements: List[Tuple[List[float], DocumentElement]] = []
            positioned_elements.sort(key=lambda item: (item[0][1], item[0][0]))
            for bbox_item, elem in positioned_elements:
                if not merged_elements:
                    merged_elements.append((bbox_item, elem))
                    continue
                prev_bbox, prev_elem = merged_elements[-1]

                same_line = abs(bbox_item[1] - prev_bbox[1]) <= 3.0 and abs(bbox_item[3] - prev_bbox[3]) <= 3.0
                h_gap = bbox_item[0] - prev_bbox[2]
                if same_line and -3.0 <= h_gap <= 14.0:
                    if elem.type == "heading" and prev_elem.type == "heading":
                        prev_elem.content = f"{prev_elem.content} {getattr(elem, 'content', '')}".strip()
                        if prev_elem.positioned_lines and elem.positioned_lines:
                            prev_elem.positioned_lines[0].spans = (prev_elem.positioned_lines[0].spans or []) + (elem.positioned_lines[0].spans or [])
                            prev_elem.positioned_lines[0].text = prev_elem.content
                            prev_elem.positioned_lines[0].bbox[2] = max(prev_elem.positioned_lines[0].bbox[2], bbox_item[2])
                        prev_bbox[2] = max(prev_bbox[2], bbox_item[2])
                        prev_bbox[3] = max(prev_bbox[3], bbox_item[3])
                        continue
                    elif elem.type == "paragraph" and prev_elem.type == "paragraph":
                        join_str = "" if h_gap < 1.0 else " "
                        prev_elem.content = f"{prev_elem.content}{join_str}{getattr(elem, 'content', '')}".strip()
                        if prev_elem.positioned_lines and elem.positioned_lines:
                            # Keep exact positioned lines / spans if they have baseline or X gap differences
                            prev_elem.positioned_lines[-1].spans = (prev_elem.positioned_lines[-1].spans or []) + (elem.positioned_lines[0].spans or [])
                            prev_elem.positioned_lines[-1].text = f"{prev_elem.positioned_lines[-1].text}{join_str}{elem.positioned_lines[0].text}".strip()
                            prev_elem.positioned_lines[-1].bbox[2] = max(prev_elem.positioned_lines[-1].bbox[2], bbox_item[2])
                        prev_bbox[2] = max(prev_bbox[2], bbox_item[2])
                        prev_bbox[3] = max(prev_bbox[3], bbox_item[3])
                        continue
                    elif prev_elem.type == "list" and elem.type == "paragraph":
                        if getattr(prev_elem, "items", None):
                            join_str = "" if h_gap < 1.0 else " "
                            prev_elem.items[-1] = f"{prev_elem.items[-1]}{join_str}{getattr(elem, 'content', '')}".strip()
                            if prev_elem.positioned_lines and elem.positioned_lines:
                                prev_elem.positioned_lines.extend(elem.positioned_lines)
                            prev_bbox[2] = max(prev_bbox[2], bbox_item[2])
                            prev_bbox[3] = max(prev_bbox[3], bbox_item[3])
                            continue

                gap = bbox_item[1] - prev_bbox[3]
                same_column = (
                    min(bbox_item[2], prev_bbox[2]) - max(bbox_item[0], prev_bbox[0]) > 10.0
                    or abs(bbox_item[0] - prev_bbox[0]) <= 30.0
                )
                if elem.type == "paragraph" and 0.0 <= gap <= 14.0 and same_column:
                    words = getattr(elem, "content", "").split()
                    first_w = words[0] if words else ""
                    if prev_elem.type == "list" and getattr(prev_elem, "items", None):
                        last_item = prev_elem.items[-1].strip()
                        ends_terminal = bool(last_item and last_item[-1] in (";", ".", ":"))
                        is_list_cont = bool(
                            first_w
                            and not ends_terminal
                            and (first_w[0].islower() or first_w.lower() in ("and", "or", "to", "in", "of", "for", "buffer", "contents", "are"))
                        )
                        if is_list_cont:
                            prev_elem.items[-1] += " " + getattr(elem, "content", "")
                            if prev_elem.positioned_lines and elem.positioned_lines:
                                prev_elem.positioned_lines.extend(elem.positioned_lines)
                            prev_bbox[2] = max(prev_bbox[2], bbox_item[2])
                            prev_bbox[3] = max(prev_bbox[3], bbox_item[3])
                            continue
                merged_elements.append((bbox_item, elem))
            positioned_elements = merged_elements

            # 3b. Extract native PDF vector drawings & synthesized tall matrix brackets
            bracket_strokes_pt = synthesize_matrix_bracket_strokes(page_bracket_pieces)
            vec_diagrams = extract_pdf_vector_diagrams(
                page,
                page_num=page_num,
                excluded_table_bboxes=[list(tb) for tb in table_bboxes],
                extra_bracket_strokes_pt=bracket_strokes_pt,
            )
            for vd in vec_diagrams:
                diag_elem = DiagramElement(
                    type="diagram",
                    diagram_id=vd["diagram_id"],
                    file_path="",
                    description=vd["description"],
                    width_mm=vd["width_mm"],
                    height_mm=vd["height_mm"],
                    bbox=vd["bbox"],
                    vector_strokes=vd["vector_strokes"],
                    vectorization_mode="centerline",
                )
                positioned_elements.append((vd["bbox"], diag_elem))

            # 4. Scanned Page Detection and OCR
            # Only treat page as scanned when virtually no native PDF text exists (avoid firing on short caption + matplotlib figure pages)
            page_area_pt = max(1.0, width_pt * height_pt)
            has_large_bg_img = any(
                (el.type == "image" and el.bbox and ((el.bbox[2] - el.bbox[0]) * (el.bbox[3] - el.bbox[1])) >= 0.65 * page_area_pt)
                for _, el in positioned_elements
            )
            has_scanned = bool(
                ocr_mode == "force"
                or (page_chars < 15 and (len(image_list) > 0 or (len(page.get_drawings()) > 0 and not vec_diagrams)))
                or (has_large_bg_img and page_chars < 60)
            )
            text_density = min(1.0, round(page_chars / 400.0, 2))

            if ocr_mode == "force" or (ocr_mode == "auto" and has_scanned):
                try:
                    scan_dpi = 150 if total_pdf_pages > 30 else 200
                    pix = page.get_pixmap(dpi=scan_dpi, alpha=False)
                    page_img_path = assets_dir / f"page_{page_num}_scanned.png"
                    pix.save(str(page_img_path))

                    # Zero-copy conversion from PyMuPDF RGB pixmap buffer to OpenCV BGR (avoids PNG re-encode+decode)
                    rgb_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    img_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR) if pix.n == 3 else cv2.cvtColor(rgb_np, cv2.COLOR_GRAY2BGR)
                    pix = None

                    ocr_results = OcrService.extract_text(img_np)
                    del img_np, rgb_np
                    scale = 72.0 / float(scan_dpi)  # Scale from scan DPI back to 72 pt

                    for idx, item in enumerate(ocr_results):
                        txt = item["text"]
                        conf = item["confidence"]
                        obbox = [round(c * scale, 1) for c in item["bbox"]]
                        page_chars += len(txt)

                        if idx == 0 and len(txt) < 60:
                            elem = HeadingElement(
                                type="heading",
                                content=txt,
                                level=1,
                                bbox=obbox,
                                ocr_confidence=conf,
                                ocr_corrected=False,
                            )
                        else:
                            elem = ParagraphElement(
                                type="paragraph",
                                content=txt,
                                bbox=obbox,
                                ocr_confidence=conf,
                                ocr_corrected=False,
                            )
                        positioned_elements.append((obbox, elem))

                    text_density = min(1.0, round(page_chars / 400.0, 2))

                except Exception as e:
                    logger.error(f"OCR failed on scanned page {page_num}: {e}")

            # 5. Order all elements using reading-order algorithm
            ordered_elements = self._sort_reading_order(positioned_elements, width_pt, height_pt)

            pages.append(
                DocumentPage(
                    page_number=page_num,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    width_mm=width_mm,
                    height_mm=height_mm,
                    elements=ordered_elements,
                    has_scanned_content=has_scanned,
                    text_density=text_density,
                )
            )
            if total_pdf_pages > 30 and page_num % 25 == 0:
                import gc
                gc.collect()

        doc.close()
        return pages
