import re
from typing import List, Optional, Tuple
from pathlib import Path

from app.models.document_schemas import (
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    ListElement,
    TableElement,
    DocumentElement,
)

class TxtParser:
    """
    Parses plain text, Markdown, and pasted text into structured Intermediate Document
    elements: headings, decimal subheadings, bullet/numbered/alpha/roman lists,
    fenced code blocks, GFM tables, paragraph breaks, Unicode preservation, and
    automatic vertical pagination for long documents.
    """

    BULLET_REGEX = re.compile(r"^[\*\-\+•◦▪▫–—\u2022\u2023\u25E6\u2043\u2219]\s+(.+)$")
    MARKDOWN_HEADING_REGEX = re.compile(r"^(#{1,6})\s+(.+)$")
    DECIMAL_HEADING_REGEX = re.compile(r"^(\d+(?:\.\d+)+)\s+(.+)$")
    SECTION_HEADING_REGEX = re.compile(r"^(\d+)[\.\)]\s+([A-Z0-9\s\-_:]{3,80})$")
    NUMBERED_LIST_REGEX = re.compile(r"^(\d{1,3})[\.\)]\s+(.+)$")
    ALPHA_LIST_REGEX = re.compile(r"^([a-zA-Z])[\.\)]\s+(.+)$")
    ROMAN_LIST_REGEX = re.compile(r"^([ivxlcdmIVXLCDM]{1,5})[\.\)]\s+(.+)$")
    MD_TABLE_SEP_REGEX = re.compile(r"^\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?$")

    def __init__(self):
        pass

    @staticmethod
    def _paginate_elements(
        elements: List[DocumentElement],
        page_width_mm: float,
        page_height_mm: float,
    ) -> List[DocumentPage]:
        usable_h_mm = max(120.0, page_height_mm - 40.0)
        width_pt = page_width_mm * 72.0 / 25.4
        height_pt = page_height_mm * 72.0 / 25.4

        def _estimate_h(el: DocumentElement) -> float:
            if el.type == "heading":
                return 12.0 if el.level == 1 else 9.5
            if el.type == "list":
                return max(8.0, sum(max(1, len(it) // 70 + 1) * 5.8 for it in el.items) + 3.0)
            if el.type == "table":
                return max(12.0, (len(el.rows) + 1) * 7.5 + 4.0)
            content = getattr(el, "content", "") or ""
            lines_n = sum(max(1, len(ln) // 75 + 1) for ln in (content.splitlines() or [content]))
            return max(6.0, lines_n * 5.8 + 3.5)

        pages: List[DocumentPage] = []
        cur_elems: List[DocumentElement] = []
        cur_h = 0.0
        for el in elements:
            eh = _estimate_h(el)
            if cur_elems and (cur_h + eh) > usable_h_mm:
                pages.append(DocumentPage(
                    page_number=len(pages) + 1,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    width_mm=page_width_mm,
                    height_mm=page_height_mm,
                    elements=cur_elems,
                    has_scanned_content=False,
                    text_density=1.0,
                ))
                cur_elems = []
                cur_h = 0.0
            cur_elems.append(el)
            cur_h += eh

        if cur_elems or not pages:
            pages.append(DocumentPage(
                page_number=len(pages) + 1,
                width_pt=width_pt,
                height_pt=height_pt,
                width_mm=page_width_mm,
                height_mm=page_height_mm,
                elements=cur_elems,
                has_scanned_content=False,
                text_density=1.0 if cur_elems else 0.0,
            ))
        return pages

    def parse_text(
        self, text: str, page_width_mm: float = 210.0, page_height_mm: float = 297.0
    ) -> List[DocumentPage]:
        # Normalize line endings
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = normalized.split("\n")

        elements: List[DocumentElement] = []
        cur_para_lines: List[str] = []
        cur_list_items: List[str] = []
        cur_list_type: Optional[str] = None
        in_code_fence = False
        fence_marker = ""
        code_lines: List[str] = []

        def flush_para():
            nonlocal cur_para_lines
            if cur_para_lines:
                # Preserve intentional line breaks for verse/poetry (3+ short lines ending with punctuation)
                is_verse = (
                    len(cur_para_lines) >= 3
                    and all(len(ln) <= 50 for ln in cur_para_lines)
                    and sum(1 for ln in cur_para_lines if ln.endswith((",", ";", "!", "?", "."))) >= len(cur_para_lines) - 1
                )
                sep = "\n" if is_verse else " "
                para_content = sep.join(cur_para_lines).strip()
                if para_content:
                    elements.append(ParagraphElement(type="paragraph", content=para_content))
                cur_para_lines = []

        def flush_list():
            nonlocal cur_list_items, cur_list_type
            if cur_list_items and cur_list_type:
                elements.append(
                    ListElement(
                        type="list",
                        list_type="bullet" if cur_list_type == "bullet" else "numbered",
                        items=list(cur_list_items),
                    )
                )
                cur_list_items = []
                cur_list_type = None

        def _is_sequential_numbered_run(start_idx: int) -> bool:
            """True if the line at start_idx is followed immediately by another numbered item (n+1)."""
            cur_m = self.NUMBERED_LIST_REGEX.match(lines[start_idx].strip())
            if not cur_m or start_idx + 1 >= len(lines):
                return False
            nxt = lines[start_idx + 1].strip()
            nxt_m = self.NUMBERED_LIST_REGEX.match(nxt)
            return bool(nxt_m and int(nxt_m.group(1)) == int(cur_m.group(1)) + 1)

        def _split_md_row(row_str: str) -> List[str]:
            s = row_str.strip()
            if s.startswith("|"):
                s = s[1:]
            if s.endswith("|"):
                s = s[:-1]
            return [c.strip() for c in s.split("|")]

        idx = 0
        is_first_non_empty = True

        while idx < len(lines):
            raw_line = lines[idx]
            line = raw_line.strip()

            # 0. Fenced Markdown code blocks (``` or ~~~) — never interpret internals as headings/lists
            if line.startswith(("```", "~~~")):
                marker = line[:3]
                if not in_code_fence:
                    flush_para()
                    flush_list()
                    in_code_fence = True
                    fence_marker = marker
                    code_lines = []
                elif marker == fence_marker:
                    if code_lines:
                        elements.append(ParagraphElement(type="paragraph", content="\n".join(code_lines)))
                    in_code_fence = False
                    fence_marker = ""
                    code_lines = []
                idx += 1
                continue

            if in_code_fence:
                code_lines.append(raw_line.rstrip())
                is_first_non_empty = False
                idx += 1
                continue

            # Empty blank line: paragraph / list boundary
            if not line:
                flush_para()
                flush_list()
                idx += 1
                continue

            prev_line_empty = (idx == 0 or not lines[idx - 1].strip())
            next_line_empty = (idx + 1 >= len(lines) or not lines[idx + 1].strip())

            # 0b. GFM Markdown table (| H1 | H2 | followed by |---|---|)
            if "|" in line and idx + 1 < len(lines) and self.MD_TABLE_SEP_REGEX.match(lines[idx + 1].strip()):
                flush_para()
                flush_list()
                headers = _split_md_row(line)
                idx += 2
                rows: List[List[str]] = []
                while idx < len(lines):
                    rline = lines[idx].strip()
                    if not rline or "|" not in rline:
                        break
                    rows.append(_split_md_row(rline))
                    idx += 1
                elements.append(TableElement(type="table", headers=headers, rows=rows))
                is_first_non_empty = False
                continue

            # 1. Check for Markdown Heading (# ... ######)
            md_match = self.MARKDOWN_HEADING_REGEX.match(line)
            if md_match:
                flush_para()
                flush_list()
                level = min(6, len(md_match.group(1)))
                elements.append(HeadingElement(type="heading", content=md_match.group(2).strip(), level=level))
                is_first_non_empty = False
                idx += 1
                continue

            # 2. Check for underline heading (Title followed by === or ---)
            if idx + 1 < len(lines):
                next_line = lines[idx + 1].strip()
                if next_line and set(next_line).issubset({"="}) and len(next_line) >= 3:
                    flush_para()
                    flush_list()
                    elements.append(HeadingElement(type="heading", content=line, level=1))
                    is_first_non_empty = False
                    idx += 2
                    continue
                elif next_line and set(next_line).issubset({"-"}) and len(next_line) >= 3:
                    flush_para()
                    flush_list()
                    elements.append(HeadingElement(type="heading", content=line, level=2))
                    is_first_non_empty = False
                    idx += 2
                    continue

            # 3. Check for Decimal Subheadings (e.g. "1.1 Supported Inputs", "1.1.1 Feature Details")
            # Decimal numbering is ALWAYS a heading, never an ordinary numbered list
            dec_match = self.DECIMAL_HEADING_REGEX.match(line)
            if dec_match:
                flush_para()
                flush_list()
                num_prefix = dec_match.group(1)
                title_content = dec_match.group(2).strip()
                # Level based on dot count: 1.1 -> level 2, 1.1.1 -> level 3
                level = min(6, num_prefix.count(".") + 1)
                elements.append(HeadingElement(type="heading", content=f"{num_prefix} {title_content}", level=level))
                is_first_non_empty = False
                idx += 1
                continue

            # 4. Check for Numbered Section Headings (e.g. "1. PROJECT OVERVIEW", or standalone Title-Case "1. Project Overview")
            # Do NOT force sequential ALL-CAPS list items ("1. POWER ON\n2. PRESS START") into headings.
            in_numbered_seq = cur_list_type == "numbered" or _is_sequential_numbered_run(idx)
            sec_match = self.SECTION_HEADING_REGEX.match(line)
            if sec_match and not in_numbered_seq:
                num_prefix = sec_match.group(1)
                title_content = sec_match.group(2).strip()
                if title_content.isupper() or next_line_empty:
                    flush_para()
                    flush_list()
                    elements.append(HeadingElement(type="heading", content=f"{num_prefix}. {title_content}", level=2))
                    is_first_non_empty = False
                    idx += 1
                    continue

            if prev_line_empty and next_line_empty and len(line) <= 65:
                tc_match = self.NUMBERED_LIST_REGEX.match(line)
                if tc_match:
                    tc_body = tc_match.group(2).strip()
                    next_non_empty = next((lines[j].strip() for j in range(idx + 1, len(lines)) if lines[j].strip()), "")
                    next_num_match = self.NUMBERED_LIST_REGEX.match(next_non_empty)
                    cur_num_val = int(tc_match.group(1))
                    next_is_continuation = (
                        next_num_match is not None
                        and int(next_num_match.group(1)) == cur_num_val + 1
                    )
                    if (
                        not tc_body.endswith((".", ",", ";"))
                        and not next_is_continuation
                        and len(tc_body.split()) <= 8
                    ):
                        flush_para()
                        flush_list()
                        elements.append(HeadingElement(type="heading", content=f"{tc_match.group(1)}. {tc_body}", level=2))
                        is_first_non_empty = False
                        idx += 1
                        continue

            # 5. Check for Main Document Title
            # First non-empty standalone short line before paragraphs
            if is_first_non_empty and len(line) <= 80 and (next_line_empty or line.isupper()):
                if not self.BULLET_REGEX.match(line) and not self.NUMBERED_LIST_REGEX.match(line):
                    flush_para()
                    flush_list()
                    elements.append(HeadingElement(type="heading", content=line, level=1))
                    is_first_non_empty = False
                    idx += 1
                    continue

            is_first_non_empty = False

            # 6. Check for Bullet List Item
            bullet_match = self.BULLET_REGEX.match(line)
            if bullet_match:
                flush_para()
                if cur_list_type != "bullet":
                    flush_list()
                    cur_list_type = "bullet"
                cur_list_items.append(bullet_match.group(1).strip())
                idx += 1
                continue

            # 7. Check for Numbered List Item
            num_match = self.NUMBERED_LIST_REGEX.match(line)
            if num_match:
                item_content = num_match.group(2).strip()

                # Only promote standalone ALL-CAPS numbered lines to heading when NOT part of a numbered sequence
                if item_content.isupper() and len(item_content) < 60 and not in_numbered_seq:
                    flush_para()
                    flush_list()
                    elements.append(HeadingElement(type="heading", content=line, level=2))
                    idx += 1
                    continue

                # Numbered list item
                flush_para()
                if cur_list_type != "numbered":
                    flush_list()
                    cur_list_type = "numbered"
                cur_list_items.append(item_content)
                idx += 1
                continue

            # 7b. Check for Roman / Alpha list items (only when >= 2 consecutive items or already inside one)
            rom_match = self.ROMAN_LIST_REGEX.match(line)
            alp_match = self.ALPHA_LIST_REGEX.match(line)
            if rom_match or alp_match:
                next_non_empty_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
                is_rom_seq = bool(
                    rom_match and (cur_list_type == "numbered" or self.ROMAN_LIST_REGEX.match(next_non_empty_line))
                )
                is_alp_seq = bool(
                    alp_match and (cur_list_type == "numbered" or self.ALPHA_LIST_REGEX.match(next_non_empty_line))
                )
                if is_rom_seq or is_alp_seq:
                    flush_para()
                    if cur_list_type != "numbered":
                        flush_list()
                        cur_list_type = "numbered"
                    m_obj = rom_match if (is_rom_seq and (not is_alp_seq or len(rom_match.group(1)) > 1 or cur_list_type == "numbered")) else alp_match
                    cur_list_items.append(m_obj.group(2).strip())
                    idx += 1
                    continue

            # 8. Check for Standalone Uppercase Section Heading (ignore short bare acronyms like "NASA")
            if (
                prev_line_empty
                and next_line_empty
                and 5 <= len(line) <= 65
                and line.isupper()
                and not line.endswith((".", ",", ";", ":"))
                and (" " in line or len(line) >= 7)
            ):
                flush_para()
                flush_list()
                elements.append(HeadingElement(type="heading", content=line, level=2))
                idx += 1
                continue

            # 9. Normal paragraph line: accumulate wrapped lines
            flush_list()
            cur_para_lines.append(line)
            idx += 1

        if in_code_fence and code_lines:
            elements.append(ParagraphElement(type="paragraph", content="\n".join(code_lines)))
        flush_para()
        flush_list()

        return self._paginate_elements(elements, page_width_mm, page_height_mm)

    def parse_file(self, file_path: Path) -> List[DocumentPage]:
        # Detect UTF-32 / UTF-16 BOM before UTF-8 and latin-1 fallback
        raw_bytes = Path(file_path).read_bytes()
        if raw_bytes.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
            text = raw_bytes.decode("utf-32")
        elif raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = raw_bytes.decode("utf-16")
        else:
            try:
                text = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw_bytes.decode("latin-1")
        return self.parse_text(text)
