import re
from typing import List, Optional, Tuple
from pathlib import Path

from app.models.document_schemas import (
    DocumentPage,
    HeadingElement,
    ParagraphElement,
    ListElement,
    DocumentElement,
)

class TxtParser:
    """
    Parses plain text and pasted text into structured Intermediate Document elements,
    identifying headings, decimal subheadings, bullet/numbered lists, paragraph breaks,
    and preserving all Unicode characters.
    """

    BULLET_REGEX = re.compile(r"^[\*\-\+•◦▪▫–—\u2022\u2023\u25E6\u2043\u2219]\s+(.+)$")
    MARKDOWN_HEADING_REGEX = re.compile(r"^(#{1,6})\s+(.+)$")
    DECIMAL_HEADING_REGEX = re.compile(r"^(\d+(?:\.\d+)+)\s+(.+)$")
    SECTION_HEADING_REGEX = re.compile(r"^(\d+)[\.\)]\s+([A-Z0-9\s\-_:]{3,80})$")
    NUMBERED_LIST_REGEX = re.compile(r"^(\d{1,3})[\.\)]\s+(.+)$")

    def __init__(self):
        pass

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

        def flush_para():
            nonlocal cur_para_lines
            if cur_para_lines:
                # Combine physical wrapped lines belonging to the same paragraph
                para_content = " ".join(cur_para_lines).strip()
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

        idx = 0
        is_first_non_empty = True

        while idx < len(lines):
            raw_line = lines[idx]
            line = raw_line.strip()

            # Empty blank line: paragraph / list boundary
            if not line:
                flush_para()
                flush_list()
                idx += 1
                continue

            prev_line_empty = (idx == 0 or not lines[idx - 1].strip())
            next_line_empty = (idx + 1 >= len(lines) or not lines[idx + 1].strip())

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

            # 4. Check for Numbered Section Headings (e.g. "1. PROJECT OVERVIEW" or "2. ARCHITECTURE")
            sec_match = self.SECTION_HEADING_REGEX.match(line)
            if sec_match:
                num_prefix = sec_match.group(1)
                title_content = sec_match.group(2).strip()
                # If uppercase or followed by blank line, it's a section heading
                if title_content.isupper() or next_line_empty:
                    flush_para()
                    flush_list()
                    elements.append(HeadingElement(type="heading", content=f"{num_prefix}. {title_content}", level=2))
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
                num_val = int(num_match.group(1))
                item_content = num_match.group(2).strip()

                # Verify list evidence vs heading:
                # If line is all UPPERCASE without sentence punctuation, it's a heading
                if item_content.isupper() and len(item_content) < 60:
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

            # 8. Check for Standalone Uppercase Section Heading
            if prev_line_empty and next_line_empty and len(line) <= 65 and line.isupper() and not line.endswith((".", ",", ";", ":")):
                flush_para()
                flush_list()
                # Retain original uppercase text
                elements.append(HeadingElement(type="heading", content=line, level=2))
                idx += 1
                continue

            # 9. Normal paragraph line: accumulate wrapped lines
            flush_list()
            cur_para_lines.append(line)
            idx += 1

        flush_para()
        flush_list()

        page = DocumentPage(
            page_number=1,
            width_pt=page_width_mm * 72.0 / 25.4,
            height_pt=page_height_mm * 72.0 / 25.4,
            width_mm=page_width_mm,
            height_mm=page_height_mm,
            elements=elements,
            has_scanned_content=False,
            text_density=1.0,
        )

        return [page]

    def parse_file(self, file_path: Path) -> List[DocumentPage]:
        # Preserve Unicode characters without silent replacement
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="latin-1") as f:
                text = f.read()
        return self.parse_text(text)
