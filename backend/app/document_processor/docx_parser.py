import docx
import re
import logging
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from docx.shared import Inches, Pt, RGBColor
from docx.oxml.ns import qn

from app.models.document_schemas import (
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    ListElement,
    TableElement,
    ImageElement,
    TextFormatting,
    TextRun,
    DocumentElement,
)
from app.document_processor.ocr_helper import OcrService

logger = logging.getLogger(__name__)

class DocxParser:
    """
    Extracts structured content, styles, tables, headings, and embedded images
    from Microsoft Word DOCX documents using python-docx.
    Preserves run-level formatting (bold, italic, underline, font family, font size,
    font color, highlight, superscript, subscript) and structural order.
    """

    BULLET_REGEX = re.compile(r"^[\*\-\+•◦▪▫–—\u2022\u2023\u25E6\u2043\u2219]\s+(.+)$")
    NUMBERED_REGEX = re.compile(r"^(\d{1,3}[\.\)]|\(\d{1,3}\))\s+(.+)$")

    def __init__(self):
        pass

    def _extract_run_formatting(self, run) -> TextFormatting:
        bold = bool(run.bold)
        italic = bool(run.italic)
        underline = bool(run.underline)
        font_name = run.font.name
        font_size_pt = round(run.font.size.pt, 1) if run.font.size else None

        # Font color (RGB Hex)
        color = None
        try:
            if run.font.color and run.font.color.rgb:
                color = f"#{str(run.font.color.rgb)}"
        except Exception:
            pass

        # Highlight color
        highlight = None
        try:
            if run.font.highlight_color:
                highlight = str(run.font.highlight_color).split()[0]
        except Exception:
            pass

        # Superscript / Subscript
        superscript = bool(run.font.superscript)
        subscript = bool(run.font.subscript)

        return TextFormatting(
            bold=bold,
            italic=italic,
            underline=underline,
            font_name=font_name,
            font_size_pt=font_size_pt,
            color=color,
            highlight=highlight,
            superscript=superscript,
            subscript=subscript,
        )

    def _resolve_numpr_list_kind(self, doc, num_pr) -> str:
        """Inspects numbering.xml to distinguish ordered lists from bullets."""
        try:
            num_id_el = num_pr.find(qn("w:numId"))
            ilvl_el = num_pr.find(qn("w:ilvl"))
            if num_id_el is None:
                return "bullet"
            num_id = num_id_el.get(qn("w:val"))
            ilvl = ilvl_el.get(qn("w:val")) if ilvl_el is not None else "0"
            numbering_part = getattr(doc.part, "numbering_part", None)
            if numbering_part is None:
                return "bullet"
            num_root = numbering_part.element
            abs_id = None
            for num in num_root.findall(qn("w:num")):
                if num.get(qn("w:numId")) == num_id:
                    abs_el = num.find(qn("w:abstractNumId"))
                    if abs_el is not None:
                        abs_id = abs_el.get(qn("w:val"))
                    break
            if abs_id is None:
                return "bullet"
            for abs_num in num_root.findall(qn("w:abstractNum")):
                if abs_num.get(qn("w:abstractNumId")) == abs_id:
                    for lvl in abs_num.findall(qn("w:lvl")):
                        if lvl.get(qn("w:ilvl")) == ilvl:
                            nf = lvl.find(qn("w:numFmt"))
                            val = (nf.get(qn("w:val")) if nf is not None else "").lower()
                            if val in ("decimal", "lowerroman", "upperroman", "lowerletter", "upperletter", "ordinal"):
                                return "numbered"
                            return "bullet"
        except Exception:
            pass
        return "bullet"

    def _section_dims_mm(self, sect_pr, default_w: float, default_h: float) -> Tuple[float, float]:
        """Reads page width/height in mm from an OpenXML <w:sectPr> element."""
        try:
            pg_sz = sect_pr.find(qn("w:pgSz"))
            if pg_sz is not None:
                w_tw = pg_sz.get(qn("w:w"))
                h_tw = pg_sz.get(qn("w:h"))
                if w_tw and h_tw:
                    return round(int(w_tw) / 1440.0 * 25.4, 1), round(int(h_tw) / 1440.0 * 25.4, 1)
        except Exception:
            pass
        return default_w, default_h

    def parse(self, file_path: Path, assets_dir: Path) -> List[DocumentPage]:
        doc = docx.Document(file_path)

        # 1. Initial page dimensions from section 0 (updated per section break below)
        page_width_mm = 210.0
        page_height_mm = 297.0
        if doc.sections:
            sec = doc.sections[0]
            if sec.page_width and sec.page_height:
                page_width_mm = round(sec.page_width.inches * 25.4, 1)
                page_height_mm = round(sec.page_height.inches * 25.4, 1)

        width_pt = round(page_width_mm * 72.0 / 25.4, 1)
        height_pt = round(page_height_mm * 72.0 / 25.4, 1)

        # Capture non-empty header/footer text (only unique entries)
        doc_headers: List[str] = []
        doc_footers: List[str] = []
        for sec in doc.sections:
            h_txt = " ".join(p.text.strip() for p in sec.header.paragraphs if p.text.strip()) if sec.header else ""
            if h_txt and h_txt not in doc_headers:
                doc_headers.append(OcrService.normalize_pua_and_symbols(h_txt))
            f_txt = " ".join(p.text.strip() for p in sec.footer.paragraphs if p.text.strip()) if sec.footer else ""
            if f_txt and f_txt not in doc_footers:
                doc_footers.append(OcrService.normalize_pua_and_symbols(f_txt))

        assets_dir.mkdir(parents=True, exist_ok=True)
        pages: List[DocumentPage] = []
        current_page_elements: List[DocumentElement] = []
        current_page_height_mm: float = 0.0
        usable_page_height_mm: float = max(100.0, page_height_mm - 40.0)

        for h_txt in doc_headers:
            current_page_elements.append(
                ParagraphElement(type="paragraph", content=h_txt, formatting=TextFormatting(font_size_pt=9.0))
            )
            current_page_height_mm += 6.0

        image_counter = 1
        handled_rids = set()

        current_list_items: List[str] = []
        current_list_type: Optional[str] = None

        def flush_list():
            nonlocal current_list_items, current_list_type
            if current_list_items and current_list_type:
                current_page_elements.append(
                    ListElement(
                        type="list",
                        list_type="bullet" if current_list_type == "bullet" else "numbered",
                        items=list(current_list_items),
                    )
                )
                current_list_items = []
                current_list_type = None

        def push_page():
            nonlocal current_page_elements, current_page_height_mm
            flush_list()
            if not current_page_elements:
                return
            p_num = len(pages) + 1
            page = DocumentPage(
                page_number=p_num,
                width_pt=width_pt,
                height_pt=height_pt,
                width_mm=page_width_mm,
                height_mm=page_height_mm,
                elements=list(current_page_elements),
                has_scanned_content=False,
                text_density=1.0,
            )
            pages.append(page)
            current_page_elements = []
            current_page_height_mm = 0.0

        # Iterate through paragraphs and tables in sequential document order via doc.element.body
        for child in doc.element.body:
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

            if tag == "p":
                has_page_break = bool(child.xpath('.//w:br[@w:type="page"] or .//w:lastRenderedPageBreak'))
                if has_page_break and current_page_elements:
                    push_page()

                p = docx.text.paragraph.Paragraph(child, doc)

                # Check if paragraph contains inline images (drawings)
                for run in p.runs:
                    drawing_elements = []
                    try:
                        drawing_elements = run._r.xpath(".//a:blip/@r:embed")
                    except Exception:
                        pass
                    for r_id in drawing_elements:
                        if r_id in doc.part.rels and r_id not in handled_rids:
                            rel = doc.part.rels[r_id]
                            if getattr(rel, 'is_external', False):
                                continue
                            handled_rids.add(r_id)
                            try:
                                img_part = rel.target_part
                                blob = img_part.blob
                                nparr = np.frombuffer(blob, np.uint8)
                                dec = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                                if dec is None:
                                    continue
                                ih, iw = dec.shape[:2]

                                # Skip tiny inline icons (like relational operator symbols) from standalone blocks
                                if iw <= 40 and ih <= 32:
                                    continue

                                ext = Path(rel.target_ref).suffix or ".png"
                                img_filename = f"docx_img_{image_counter}{ext}"
                                img_save_path = assets_dir / img_filename
                                with open(img_save_path, "wb") as f:
                                    f.write(blob)

                                gray = cv2.cvtColor(dec, cv2.COLOR_BGR2GRAY)
                                is_diag = bool(np.mean(gray < 240) > 0.01)

                                try:
                                    from app.core.config import WORKSPACE_DIR
                                    rel_img_path = img_save_path.relative_to(WORKSPACE_DIR).as_posix()
                                except ValueError:
                                    try:
                                        rel_img_path = img_save_path.relative_to(assets_dir.parent.parent.parent).as_posix()
                                    except ValueError:
                                        rel_img_path = img_save_path.as_posix()

                                img_elem = ImageElement(
                                    type="image",
                                    image_id=f"IMG_{image_counter}",
                                    file_path=rel_img_path,
                                    width_mm=round(min(160.0, iw * 0.264), 1),
                                    height_mm=round(min(110.0, ih * 0.264), 1),
                                    is_diagram=is_diag,
                                    caption=f"Embedded Graphic {image_counter}",
                                )
                                image_counter += 1

                                elem_h = min(80.0, max(25.0, img_elem.height_mm))
                                if current_page_height_mm + elem_h > usable_page_height_mm and current_page_elements:
                                    push_page()

                                flush_list()
                                current_page_elements.append(img_elem)
                                current_page_height_mm += elem_h
                            except Exception as e:
                                logger.warning(f"Error saving docx image {r_id}: {e}")

                raw_text = p.text.strip()
                if not raw_text:
                    continue

                full_text = OcrService.normalize_pua_and_symbols(raw_text)
                style_name = p.style.name.lower() if p.style else ""

                # Extract run-level formatting including <w:hyperlink> child runs
                runs: List[TextRun] = []
                has_bold = False
                has_italic = False
                has_underline = False
                first_font_name = None
                first_font_size = None
                first_color = None

                def _iter_runs_with_hyperlinks(p_elem):
                    for node in p_elem:
                        ntag = node.tag.split("}")[-1] if "}" in node.tag else node.tag
                        if ntag == "r":
                            yield docx.text.run.Run(node, p)
                        elif ntag == "hyperlink":
                            for sub in node.findall(qn("w:r")):
                                yield docx.text.run.Run(sub, p)

                for run in _iter_runs_with_hyperlinks(p._p):
                    r_text = OcrService.normalize_pua_and_symbols(run.text)
                    if not r_text:
                        continue
                    r_fmt = self._extract_run_formatting(run)
                    if r_fmt.bold:
                        has_bold = True
                    if r_fmt.italic:
                        has_italic = True
                    if r_fmt.underline:
                        has_underline = True
                    if not first_font_name and r_fmt.font_name:
                        first_font_name = r_fmt.font_name
                    if not first_font_size and r_fmt.font_size_pt:
                        first_font_size = r_fmt.font_size_pt
                    if not first_color and r_fmt.color:
                        first_color = r_fmt.color

                    runs.append(TextRun(text=r_text, formatting=r_fmt))

                dominant_formatting = TextFormatting(
                    bold=has_bold,
                    italic=has_italic,
                    underline=has_underline,
                    font_name=first_font_name,
                    font_size_pt=first_font_size,
                    color=first_color,
                )

                # Check if Heading (H1-H6, Title, Subtitle)
                is_heading = False
                heading_level = 1

                if "heading" in style_name or "title" in style_name:
                    is_heading = True
                    for digit in "123456":
                        if f"heading {digit}" in style_name or f"heading{digit}" in style_name:
                            heading_level = int(digit)
                            break
                    if "subtitle" in style_name:
                        heading_level = 2
                elif (has_bold and len(full_text) < 70 and not full_text.endswith(".")) and (
                    first_font_size and first_font_size >= 14.0
                ):
                    is_heading = True
                    heading_level = 1 if (first_font_size and first_font_size >= 18.0) else 2
                elif (
                    full_text.isupper()
                    and 3 <= len(full_text) < 70
                    and not full_text.endswith((".", ",", ";", ":"))
                ):
                    is_heading = True
                    heading_level = 2

                if is_heading:
                    flush_list()
                    elem_h = 14.0
                    if current_page_height_mm + elem_h > usable_page_height_mm and current_page_elements:
                        push_page()
                    current_page_elements.append(
                        HeadingElement(
                            type="heading",
                            content=full_text,
                            level=heading_level,
                            formatting=dominant_formatting,
                            runs=runs if runs else None,
                        )
                    )
                    current_page_height_mm += elem_h
                    continue

                # Check if List Item
                is_list_item = False
                list_kind = "bullet"

                # Signal 1: Style name
                if "list bullet" in style_name or style_name.startswith("bullet"):
                    is_list_item = True
                    list_kind = "bullet"
                elif "list number" in style_name or style_name.startswith("number"):
                    is_list_item = True
                    list_kind = "numbered"

                # Signal 2: OpenXML numbering properties (numPr -> inspect numbering.xml)
                pPr = getattr(p._p, "pPr", None)
                if not is_list_item and pPr is not None and getattr(pPr, "numPr", None) is not None:
                    is_list_item = True
                    num_match = self.NUMBERED_REGEX.match(full_text)
                    list_kind = "numbered" if num_match else self._resolve_numpr_list_kind(doc, pPr.numPr)

                # Signal 3: Text regex prefix
                if not is_list_item:
                    bm = self.BULLET_REGEX.match(full_text)
                    if bm:
                        is_list_item = True
                        list_kind = "bullet"
                        full_text = bm.group(1).strip()
                    else:
                        nm = self.NUMBERED_REGEX.match(full_text)
                        if nm and int(nm.group(1).strip("().")) < 100:
                            is_list_item = True
                            list_kind = "numbered"
                            full_text = nm.group(2).strip()

                if is_list_item:
                    if current_list_type is not None and current_list_type != list_kind:
                        flush_list()
                    current_list_type = list_kind
                    current_list_items.append(full_text)
                    current_page_height_mm += 6.0
                    continue
                else:
                    flush_list()

                # Ordinary Paragraph with run-level fidelity
                lines_count = max(1, len(full_text.splitlines()))
                elem_h = lines_count * 5.5 + 2.5
                if current_page_height_mm + elem_h > usable_page_height_mm and current_page_elements:
                    push_page()
                current_page_elements.append(
                    ParagraphElement(
                        type="paragraph",
                        content=full_text,
                        formatting=dominant_formatting,
                        runs=runs if runs else None,
                    )
                )
                current_page_height_mm += elem_h

                # Respect per-section breaks (<w:pPr><w:sectPr>) so subsequent pages use new dimensions/orientation
                sect_pr = pPr.find(qn("w:sectPr")) if pPr is not None else None
                if sect_pr is not None:
                    push_page()
                    page_width_mm, page_height_mm = self._section_dims_mm(sect_pr, page_width_mm, page_height_mm)
                    width_pt = round(page_width_mm * 72.0 / 25.4, 1)
                    height_pt = round(page_height_mm * 72.0 / 25.4, 1)
                    usable_page_height_mm = max(100.0, page_height_mm - 40.0)

            elif tag == "tbl":
                # Table element (expand horizontal gridSpan so headers/rows align cleanly)
                flush_list()
                table = docx.table.Table(child, doc)
                headers: List[str] = []
                rows: List[List[str]] = []

                for r_idx, row in enumerate(table.rows):
                    row_data: List[str] = []
                    seen_tcs = set()
                    for cell in row.cells:
                        tc_id = id(cell._tc)
                        if tc_id in seen_tcs:
                            continue
                        seen_tcs.add(tc_id)
                        cell_clean = OcrService.normalize_pua_and_symbols(cell.text.strip())
                        tc_pr = cell._tc.find(qn("w:tcPr"))
                        span_val = 1
                        if tc_pr is not None:
                            gs = tc_pr.find(qn("w:gridSpan"))
                            if gs is not None and gs.get(qn("w:val")):
                                try:
                                    span_val = max(1, int(gs.get(qn("w:val"))))
                                except ValueError:
                                    span_val = 1
                        row_data.append(cell_clean)
                        for _ in range(span_val - 1):
                            row_data.append("")

                    if not row_data:
                        continue

                    if r_idx == 0:
                        headers = row_data
                    else:
                        rows.append(row_data)

                if headers or rows:
                    tbl_h = max(10.0, len(rows) * 7.0 + 8.0)
                    if current_page_height_mm + tbl_h > usable_page_height_mm and current_page_elements:
                        push_page()
                    current_page_elements.append(TableElement(type="table", headers=headers, rows=rows))
                    current_page_height_mm += tbl_h

            elif tag == "sectPr":
                # Trailing document section dimensions apply if last section changed
                new_w, new_h = self._section_dims_mm(child, page_width_mm, page_height_mm)
                if (new_w, new_h) != (page_width_mm, page_height_mm) and current_page_elements:
                    page_width_mm, page_height_mm = new_w, new_h
                    width_pt = round(page_width_mm * 72.0 / 25.4, 1)
                    height_pt = round(page_height_mm * 72.0 / 25.4, 1)
                    usable_page_height_mm = max(100.0, page_height_mm - 40.0)

        flush_list()
        for f_txt in doc_footers:
            current_page_elements.append(
                ParagraphElement(type="paragraph", content=f_txt, formatting=TextFormatting(font_size_pt=9.0))
            )
        push_page()

        if not pages:
            # Fallback single empty page
            pages.append(
                DocumentPage(
                    page_number=1,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    width_mm=page_width_mm,
                    height_mm=page_height_mm,
                    elements=[],
                    has_scanned_content=False,
                    text_density=0.0,
                )
            )

        return pages
