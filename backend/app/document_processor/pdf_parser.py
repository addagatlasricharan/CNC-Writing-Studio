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
    TextFormatting,
    TextRun,
    DocumentElement,
)
from app.document_processor.ocr_helper import OcrService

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
        Sorts page elements (headings, paragraphs, lists, tables, images) preserving true
        reading order, handling multi-column layouts without interleaving columns.
        """
        if not items:
            return []

        # Check if page has multiple columns
        # Multi-column signal: blocks with overlapping y ranges but non-overlapping x ranges
        has_multi_column = False
        mid_x = page_width / 2.0

        left_blocks = []
        right_blocks = []

        for bbox, elem in items:
            w = bbox[2] - bbox[0]
            # If block is full-width (> 65% page width) or centered banner, it's not column-confined
            if w > page_width * 0.65:
                continue
            if bbox[2] <= mid_x + 25:
                left_blocks.append((bbox, elem))
            elif bbox[0] >= mid_x - 25:
                right_blocks.append((bbox, elem))

        # Check for vertical overlap between left and right blocks
        if left_blocks and right_blocks:
            for lb, _ in left_blocks:
                for rb, _ in right_blocks:
                    if max(lb[1], rb[1]) < min(lb[3], rb[3]) - 10:
                        has_multi_column = True
                        break
                if has_multi_column:
                    break

        if not has_multi_column:
            # Single-column: sort primarily by top-to-bottom (y0), then left-to-right (x0)
            # Use small bucket for y to handle slight misalignments
            return [it[1] for it in sorted(items, key=lambda it: (round(it[0][1], 1), it[0][0]))]

        # Multi-column layout:
        # Partition page into vertical slices at full-width elements
        full_width_dividers = []
        column_elements = []

        for bbox, elem in items:
            w = bbox[2] - bbox[0]
            if w > page_width * 0.65:
                full_width_dividers.append((bbox, elem))
            else:
                column_elements.append((bbox, elem))

        # Sort dividers by y0
        full_width_dividers.sort(key=lambda it: it[0][1])

        # Assemble bands between dividers
        result_elements: List[DocumentElement] = []
        current_y = 0.0

        for div_bbox, div_elem in full_width_dividers:
            div_y = div_bbox[1]
            # Elements above this divider
            band_elements = [it for it in column_elements if current_y <= it[0][1] < div_y]
            # Sort band elements by column (Left column first, then Right column)
            left_col = [it for it in band_elements if it[0][0] < mid_x]
            right_col = [it for it in band_elements if it[0][0] >= mid_x]

            left_col.sort(key=lambda it: it[0][1])
            right_col.sort(key=lambda it: it[0][1])

            result_elements.extend([it[1] for it in left_col])
            result_elements.extend([it[1] for it in right_col])

            # Add divider
            result_elements.append(div_elem)
            current_y = div_bbox[3]

        # Remaining elements below last divider
        remaining = [it for it in column_elements if it[0][1] >= current_y]
        left_col = [it for it in remaining if it[0][0] < mid_x]
        right_col = [it for it in remaining if it[0][0] >= mid_x]

        left_col.sort(key=lambda it: it[0][1])
        right_col.sort(key=lambda it: it[0][1])

        result_elements.extend([it[1] for it in left_col])
        result_elements.extend([it[1] for it in right_col])

        return result_elements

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

            # 1. Extract Tables with PyMuPDF find_tables()
            table_bboxes: List[Tuple[float, float, float, float]] = []
            current_page_tables: List[TableElement] = []

            try:
                tables = page.find_tables()
                if tables and tables.tables:
                    for t_idx, tab in enumerate(tables.tables):
                        extracted_table = tab.extract()
                        if extracted_table and len(extracted_table) > 0:
                            # Filter empty or redundant rows
                            clean_headers = [str(c or "").strip() for c in extracted_table[0]]
                            clean_rows = [[str(c or "").strip() for c in row] for row in extracted_table[1:]]

                            # Header-guided column re-segmentation for borderless/semi-borderless tables
                            if tab.header and len(tab.header.cells) > 1:
                                header_cells = tab.header.cells
                                num_cols = len(header_cells)
                                needs_reseg = False
                                for r in clean_rows:
                                    if len(r) < num_cols or any(r[c] == "" for c in range(1, len(r))):
                                        if len(r) > 0 and ("\n" in r[0] or len(r[0].split()) >= 3):
                                            needs_reseg = True
                                            break
                                if needs_reseg:
                                    col_spans = [(c[0], c[2]) for c in header_cells]
                                    header_y1 = max(c[3] for c in header_cells)
                                    body_bbox = fitz.Rect(tab.bbox[0], header_y1, tab.bbox[2], tab.bbox[3])
                                    words = page.get_text("words", clip=body_bbox)
                                    sorted_words = sorted(words, key=lambda w: (w[1], w[0]))
                                    w_lines = []
                                    for w in sorted_words:
                                        placed = False
                                        for line_item in w_lines:
                                            if abs(line_item["y0"] - w[1]) < 5.0:
                                                line_item["words"].append(w)
                                                line_item["y0"] = min(line_item["y0"], w[1])
                                                line_item["y1"] = max(line_item["y1"], w[3])
                                                placed = True
                                                break
                                        if not placed:
                                            w_lines.append({"y0": w[1], "y1": w[3], "words": [w]})
                                    w_lines.sort(key=lambda l: l["y0"])
                                    reconstructed_rows = []
                                    for line_item in w_lines:
                                        row_vals = ["" for _ in range(num_cols)]
                                        for w in line_item["words"]:
                                            w_mid = (w[0] + w[2]) / 2.0
                                            for col_i, (cx0, cx1) in enumerate(col_spans):
                                                if cx0 - 4.0 <= w_mid <= cx1 + 4.0:
                                                    w_clean = w[4].replace("\x96", "-").replace("\u2013", "-").replace("\u2014", "-")
                                                    row_vals[col_i] = (row_vals[col_i] + " " + w_clean).strip()
                                                    break
                                        if any(row_vals):
                                            reconstructed_rows.append(row_vals)
                                    if reconstructed_rows:
                                        clean_rows = reconstructed_rows

                            # Ensure at least headers or rows have text
                            if any(clean_headers) or any(any(r) for r in clean_rows):
                                bbox = list(tab.bbox)
                                table_bboxes.append(tuple(bbox))

                                tbl_elem = TableElement(
                                    type="table",
                                    table_id=f"TBL_{table_counter}",
                                    headers=clean_headers,
                                    rows=clean_rows,
                                    bbox=bbox,
                                )

                                # Check continuation from previous page table
                                if prev_page_last_table is not None:
                                    # If previous table was near bottom and this is near top or has same column count
                                    if (
                                        prev_page_last_table.bbox
                                        and prev_page_last_table.bbox[3] > height_pt * 0.60
                                        and bbox[1] < height_pt * 0.40
                                    ) or (len(prev_page_last_table.headers) == len(clean_headers)):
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

                    # Get image position on page if available
                    img_rects = page.get_image_rects(xref)
                    if img_rects:
                        ibox = [float(img_rects[0].x0), float(img_rects[0].y0), float(img_rects[0].x1), float(img_rects[0].y1)]
                    else:
                        ibox = [50.0, 100.0, 50.0 + base_image.get("width", 100) * 0.75, 100.0 + base_image.get("height", 100) * 0.75]

                    # Check if this image covers the whole page and is a decorative border / watermark
                    img_w_pt = ibox[2] - ibox[0]
                    img_h_pt = ibox[3] - ibox[1]
                    covers_full_page = (img_w_pt >= 0.75 * width_pt and img_h_pt >= 0.75 * height_pt)

                    is_diagram = False
                    is_decorative_frame = False

                    nparr = np.frombuffer(image_bytes, np.uint8)
                    dec = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if dec is not None:
                        gray = cv2.cvtColor(dec, cv2.COLOR_BGR2GRAY)
                        non_white = float(np.mean(gray < 240))
                        if covers_full_page and non_white < 0.05:
                            is_decorative_frame = True
                        else:
                            is_diagram = bool(non_white > 0.01)

                    if is_decorative_frame:
                        logger.debug(f"Skipping decorative slide border image on page {page_num}")
                        continue

                    img_elem = ImageElement(
                        type="image",
                        image_id=f"IMG_P{page_num}_{img_idx+1}",
                        file_path=str(img_save_path.relative_to(assets_dir.parent.parent.parent)),
                        width_mm=round(base_image.get("width", 100) * 0.264, 1),
                        height_mm=round(base_image.get("height", 100) * 0.264, 1),
                        is_diagram=is_diagram,
                        caption=f"Embedded Image (Page {page_num})",
                        bbox=ibox,
                    )
                    positioned_elements.append((ibox, img_elem))
                except Exception as e:
                    logger.warning(f"Error extracting image {img_idx} on page {page_num}: {e}")

            # 3. Extract Text Blocks & Headings
            text_page = page.get_text("dict")
            blocks = text_page.get("blocks", [])

            for block in blocks:
                if block.get("type") == 0:  # Text block
                    bbox = block.get("bbox", [0, 0, 0, 0])

                    # Check overlap with recognized tables (prevent extracting table cells as paragraphs)
                    in_table = False
                    for tb in table_bboxes:
                        # Compute intersection
                        ix0 = max(bbox[0], tb[0] - 6)
                        iy0 = max(bbox[1], tb[1] - 8)
                        ix1 = min(bbox[2], tb[2] + 6)
                        iy1 = min(bbox[3], tb[3] + 8)
                        if ix1 > ix0 and iy1 > iy0:
                            intersection_area = (ix1 - ix0) * (iy1 - iy0)
                            block_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                            if intersection_area / block_area > 0.35:
                                in_table = True
                                break
                    if in_table:
                        continue

                    all_text_in_block = "".join("".join(s.get("text", "") for s in l.get("spans", [])) for l in block.get("lines", []))
                    if not any(c.isalnum() for c in all_text_in_block):
                        continue

                    # Check if block contains MathType/Word Equation matrix spans
                    num_spans = []
                    all_spans_in_block = []
                    for l in block.get("lines", []):
                        for s in l.get("spans", []):
                            t = s.get("text", "").strip()
                            if t:
                                all_spans_in_block.append((s["bbox"], t, s))
                                if t.isdigit():
                                    num_spans.append((s["bbox"], t))

                    has_matrix = (len(num_spans) >= 4 and any(s[1] in ("A", "A =", "for") for s in all_spans_in_block))
                    if has_matrix:
                        a_spans = [s for s in all_spans_in_block if s[1] in ("A", "A=", "A =")]
                        mat_start_x = a_spans[0][0][2] if a_spans else (min(s[0][0] for s in num_spans) - 5.0)

                        prefix_spans = [s for s in all_spans_in_block if s[0][2] <= mat_start_x + 1.0 and not any(ch in s[1] for ch in "\uf0e9\uf0ea\uf0eb\uf0f9\uf0fa\uf0fb\uf03d")]
                        prefix_spans.sort(key=lambda s: s[0][0])
                        prefix_text = " ".join(t for _, t, _ in prefix_spans)
                        if not prefix_text.endswith("="):
                            prefix_text += " ="

                        mat_nums = [s for s in all_spans_in_block if s[0][0] > mat_start_x and s[1].isdigit()]
                        rows = {}
                        for bb, t, _ in mat_nums:
                            y_mid = round((bb[1] + bb[3]) / 2.0 / 8.0) * 8.0
                            rows.setdefault(y_mid, []).append((bb[0], t))

                        row_strs = []
                        for y_k in sorted(rows.keys()):
                            r_spans = sorted(rows[y_k], key=lambda x: x[0])
                            row_strs.append(" ".join(t for _, t in r_spans))

                        full_mat_text = f"{prefix_text} [ " + " ; ".join(row_strs) + " ]"
                        h_elem = HeadingElement(
                            type="heading",
                            content=full_mat_text,
                            level=1,
                            formatting=TextFormatting(bold=True, font_name="Times New Roman,Bold", font_size_pt=12.0),
                            bbox=bbox,
                        )
                        positioned_elements.append((bbox, h_elem))
                        continue

                    # Partition lines within the block: split out distinct bold headings, list items,
                    # and body paragraphs so mixed blocks do not drop or swallow surrounding text
                    sub_blocks = []
                    cur_kind = None
                    cur_lines = []

                    for line in block.get("lines", []):
                        line_parts = []
                        line_is_bold = True
                        for span in line.get("spans", []):
                            txt = span.get("text", "")
                            if not txt:
                                continue
                            line_parts.append(txt)
                            if not bool(span.get("flags", 0) & 2 or "bold" in span.get("font", "").lower()):
                                line_is_bold = False
                        l_str = "".join(line_parts).strip()
                        if not l_str:
                            continue

                        is_b = bool(self.BULLET_REGEX.match(l_str))
                        nm = self.NUMBERED_REGEX.match(l_str)
                        is_n = False
                        if nm:
                            num_str = nm.group(1).rstrip(".)")
                            if num_str.isdigit() and int(num_str) < 100:
                                is_n = True
                        is_list = is_b or is_n
                        is_h = line_is_bold and len(l_str) < 60 and not l_str.endswith(".") and not is_list

                        if is_h:
                            kind = "heading"
                        elif is_list:
                            kind = "list"
                        else:
                            kind = "text"

                        if kind == "heading":
                            if cur_lines:
                                sub_blocks.append((cur_kind == "heading", cur_lines))
                                cur_lines = []
                            sub_blocks.append((True, [line]))
                            cur_kind = None
                        elif kind == cur_kind:
                            cur_lines.append(line)
                        else:
                            if cur_lines:
                                sub_blocks.append((cur_kind == "heading", cur_lines))
                            cur_lines = [line]
                            cur_kind = kind

                    if cur_lines:
                        sub_blocks.append((cur_kind == "heading", cur_lines))

                    for is_heading_sub, sub_lines in sub_blocks:
                        block_lines: List[str] = []
                        runs: List[TextRun] = []
                        max_font_size = 0.0
                        dominant_font = None
                        is_bold = False

                        for line in sub_lines:
                            line_parts = []
                            for span in line.get("spans", []):
                                txt = span.get("text", "")
                                if not txt:
                                    continue
                                txt = txt.replace("\xa0", " ").replace("\xad", "-")
                                txt = OcrService.normalize_pua_and_symbols(txt)
                                line_parts.append(txt)
                                size = float(span.get("size", 0.0))
                                if size > max_font_size:
                                    max_font_size = size
                                font = span.get("font", "")
                                dominant_font = font
                                flags = span.get("flags", 0)
                                span_bold = bool(flags & 2 or "bold" in font.lower() or "black" in font.lower())
                                span_italic = bool(flags & 1 or "italic" in font.lower() or "oblique" in font.lower())
                                if span_bold:
                                    is_bold = True

                                color_int = span.get("color")
                                color_hex = None
                                if color_int is not None and color_int != 0:
                                    r = (color_int >> 16) & 0xFF
                                    g = (color_int >> 8) & 0xFF
                                    b = color_int & 0xFF
                                    color_hex = f"#{r:02x}{g:02x}{b:02x}"

                                runs.append(
                                    TextRun(
                                        text=txt,
                                        formatting=TextFormatting(
                                            bold=span_bold,
                                            italic=span_italic,
                                            font_name=font,
                                            font_size_pt=round(size, 1),
                                            color=color_hex,
                                        ),
                                    )
                                )

                            line_str = "".join(line_parts).strip()
                            if line_str:
                                block_lines.append(line_str)

                        if not block_lines:
                            continue

                        sb_x0 = min(l["bbox"][0] for l in sub_lines)
                        sb_y0 = min(l["bbox"][1] for l in sub_lines)
                        sb_x1 = max(l["bbox"][2] for l in sub_lines)
                        sb_y1 = max(l["bbox"][3] for l in sub_lines)
                        sb_bbox = [sb_x0, sb_y0, sb_x1, sb_y1]

                        full_block_text = "\n".join(block_lines).strip()
                        page_chars += len(full_block_text)

                        # Bullet detection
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
                                num_str = nm.group(1).rstrip(".)")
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
                            )
                            positioned_elements.append((sb_bbox, elem))
                            continue

                        if len(numbered_items) >= 2:
                            elem = ListElement(
                                type="list",
                                list_type="numbered",
                                items=numbered_items,
                                bbox=sb_bbox,
                            )
                            positioned_elements.append((sb_bbox, elem))
                            continue

                        is_heading = is_heading_sub or (
                            not self.BULLET_REGEX.match(block_lines[0])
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
                            )
                            positioned_elements.append((sb_bbox, elem))

            # Merge indented continuation lines into preceding bullet item
            merged_elements: List[Tuple[List[float], DocumentElement]] = []
            positioned_elements.sort(key=lambda item: (item[0][1], item[0][0]))
            for bbox_item, elem in positioned_elements:
                if not merged_elements:
                    merged_elements.append((bbox_item, elem))
                    continue
                prev_bbox, prev_elem = merged_elements[-1]

                # Check for horizontal span continuation on the same line
                # (e.g. "NEED FOR " and "OOP " and "PARADIGM" or split words)
                same_line = abs(bbox_item[1] - prev_bbox[1]) <= 3.0 and abs(bbox_item[3] - prev_bbox[3]) <= 3.0
                h_gap = bbox_item[0] - prev_bbox[2]
                if same_line and -3.0 <= h_gap <= 25.0:
                    if elem.type == "heading" and prev_elem.type == "heading":
                        prev_elem.content = f"{prev_elem.content} {getattr(elem, 'content', '')}".strip()
                        prev_bbox[2] = max(prev_bbox[2], bbox_item[2])
                        prev_bbox[3] = max(prev_bbox[3], bbox_item[3])
                        continue
                    elif elem.type == "paragraph" and prev_elem.type == "paragraph":
                        join_str = "" if h_gap < 1.0 else " "
                        prev_elem.content = f"{prev_elem.content}{join_str}{getattr(elem, 'content', '')}".strip()
                        prev_bbox[2] = max(prev_bbox[2], bbox_item[2])
                        prev_bbox[3] = max(prev_bbox[3], bbox_item[3])
                        continue
                    elif prev_elem.type == "list" and elem.type == "paragraph":
                        if getattr(prev_elem, "items", None):
                            join_str = "" if h_gap < 1.0 else " "
                            prev_elem.items[-1] = f"{prev_elem.items[-1]}{join_str}{getattr(elem, 'content', '')}".strip()
                            prev_bbox[2] = max(prev_bbox[2], bbox_item[2])
                            prev_bbox[3] = max(prev_bbox[3], bbox_item[3])
                            continue

                gap = bbox_item[1] - prev_bbox[3]
                if elem.type == "paragraph" and 0.0 <= gap <= 14.0:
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
                            prev_bbox[2] = max(prev_bbox[2], bbox_item[2])
                            prev_bbox[3] = max(prev_bbox[3], bbox_item[3])
                            continue
                merged_elements.append((bbox_item, elem))
            positioned_elements = merged_elements

            # 4. Scanned Page Detection and OCR
            # Detect whether page is scanned or outlined-vector (scant or no extractable font text)
            has_scanned = (page_chars < 50 and (len(image_list) > 0 or len(page.get_drawings()) > 0 or ocr_mode == "force"))
            text_density = min(1.0, round(page_chars / 400.0, 2))

            if (ocr_mode == "force" or (ocr_mode == "auto" and has_scanned)) and page_chars < 50:
                try:
                    pix = page.get_pixmap(dpi=200)
                    page_img_path = assets_dir / f"page_{page_num}_scanned.png"
                    pix.save(str(page_img_path))

                    # Run RapidOCR on the rendered page
                    pix_bytes = pix.tobytes("png")
                    img_np = cv2.imdecode(np.frombuffer(pix_bytes, np.uint8), cv2.IMREAD_COLOR)

                    ocr_results = OcrService.extract_text(img_np)
                    scale = 72.0 / 200.0  # Scale from 200 DPI to 72 pt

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

        doc.close()
        return pages
