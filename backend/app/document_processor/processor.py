import logging
import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from app.models.schemas import (
    DocumentInput,
    ExtractedContent,
    ExtractedLine,
    PageLayoutConfig,
)
from app.renderer.hershey_data import FONTS

logger = logging.getLogger(__name__)

STANDARD_PAPER_SIZES: Dict[str, Tuple[float, float]] = {
    "A3": (297.0, 420.0),
    "A4": (210.0, 297.0),
    "A5": (148.0, 210.0),
    "A6": (105.0, 148.0),
    "Letter": (215.9, 279.4),
    "Legal": (215.9, 355.6),
    "Tabloid": (279.4, 431.8),
}

@dataclass
class NegotiatedEnvelopeResult:
    layout: PageLayoutConfig
    scale_factor: float
    content_width_mm: float
    content_height_mm: float
    is_orientation_rotated: bool
    source_aspect_ratio: float
    target_aspect_ratio: float


class PageEnvelopeNegotiator:
    """
    Proportional Page-Envelope Negotiator:
    Matches incoming document aspect ratios to target page/bed boundaries
    without clipping, overflowing, or non-uniform distortion.
    """

    @staticmethod
    def negotiate(
        source_width_mm: float,
        source_height_mm: float,
        target_layout: Optional[PageLayoutConfig] = None,
        bed_width_mm: Optional[float] = None,
        bed_height_mm: Optional[float] = None,
        auto_orient: bool = True,
        fit_mode: str = "contain",  # "contain" (scale down only if needed) or "fit" (scale to fill usable area)
    ) -> NegotiatedEnvelopeResult:
        if source_width_mm <= 0.0 or source_height_mm <= 0.0:
            raise ValueError(f"Invalid source dimensions: {source_width_mm}x{source_height_mm} mm")

        base_layout = target_layout or PageLayoutConfig(
            page_width_mm=210.0,
            page_height_mm=297.0,
            margin_top_mm=20.0,
            margin_bottom_mm=20.0,
            margin_left_mm=20.0,
            margin_right_mm=20.0,
        )

        target_w = base_layout.page_width_mm
        target_h = base_layout.page_height_mm
        margin_t = base_layout.margin_top_mm
        margin_b = base_layout.margin_bottom_mm
        margin_l = base_layout.margin_left_mm
        margin_r = base_layout.margin_right_mm

        src_is_landscape = source_width_mm > source_height_mm
        tgt_is_landscape = target_w > target_h
        is_rotated = False

        if auto_orient and (src_is_landscape != tgt_is_landscape):
            can_rotate = True
            if bed_width_mm is not None and target_h > bed_width_mm:
                can_rotate = False
            if bed_height_mm is not None and target_w > bed_height_mm:
                can_rotate = False

            if can_rotate:
                target_w, target_h = target_h, target_w
                margin_l, margin_r, margin_t, margin_b = margin_t, margin_b, margin_l, margin_r
                is_rotated = True

        usable_w = target_w - margin_l - margin_r
        usable_h = target_h - margin_t - margin_b

        if usable_w < 10.0 or usable_h < 10.0:
            raise ValueError(f"Target envelope usable area too small: {usable_w:.1f}x{usable_h:.1f} mm")

        src_ar = source_width_mm / source_height_mm
        tgt_ar = usable_w / usable_h

        # Compute uniform proportional scale factor (sx = sy = s)
        scale_x = usable_w / source_width_mm
        scale_y = usable_h / source_height_mm
        max_fit_scale = min(scale_x, scale_y)

        if fit_mode == "contain":
            scale = min(1.0, max_fit_scale)
        else:
            scale = max_fit_scale

        fitted_w = source_width_mm * scale
        fitted_h = source_height_mm * scale

        slack_w = max(0.0, usable_w - fitted_w)
        slack_h = max(0.0, usable_h - fitted_h)

        # Proportional centered margins preserving envelope boundaries
        neg_margin_l = margin_l + (slack_w / 2.0)
        neg_margin_r = margin_r + (slack_w / 2.0)
        neg_margin_t = margin_t + (slack_h / 2.0)
        neg_margin_b = margin_b + (slack_h / 2.0)

        negotiated_layout = PageLayoutConfig(
            page_width_mm=round(target_w, 3),
            page_height_mm=round(target_h, 3),
            margin_left_mm=round(neg_margin_l, 3),
            margin_right_mm=round(neg_margin_r, 3),
            margin_top_mm=round(neg_margin_t, 3),
            margin_bottom_mm=round(neg_margin_b, 3),
        )

        return NegotiatedEnvelopeResult(
            layout=negotiated_layout,
            scale_factor=round(scale, 5),
            content_width_mm=round(fitted_w, 3),
            content_height_mm=round(fitted_h, 3),
            is_orientation_rotated=is_rotated,
            source_aspect_ratio=round(src_ar, 5),
            target_aspect_ratio=round(tgt_ar, 5),
        )


class BoundaryClampedWordWrapper:
    """
    Boundary-Clamped Greedy Word Wrapper:
    Performs greedy word-wrapping within the physical millimeter boundaries of the page.
    Guarantees words do not exceed margin boundaries, partitions oversized tokens safely,
    preserves word order, whitespace breaks, and uniform line spacing.
    """

    def __init__(
        self,
        font_family: str = "hershey_simplex",
        letter_spacing_mm: float = 0.4,
        word_spacing_mm: float = 2.0,
    ):
        self.font_family = font_family
        self.font_dict = FONTS.get(font_family, FONTS["hershey_simplex"])
        self.letter_spacing_mm = letter_spacing_mm
        self.word_spacing_mm = word_spacing_mm

    def measure_char_width(self, char: str, font_size_mm: float) -> float:
        scale = font_size_mm / 20.0
        glyph = self.font_dict.get(char)
        if glyph and "width" in glyph:
            return (glyph["width"] * scale) + self.letter_spacing_mm
        return (font_size_mm * 0.60) + self.letter_spacing_mm

    def measure_word_width(self, word: str, font_size_mm: float) -> float:
        if not word:
            return 0.0
        total = sum(self.measure_char_width(c, font_size_mm) for c in word)
        return max(0.1, total - self.letter_spacing_mm)

    def chunk_oversized_word(self, word: str, max_width_mm: float, font_size_mm: float) -> List[str]:
        chunks = []
        cur_chars = []
        cur_width = 0.0

        for char in word:
            cw = self.measure_char_width(char, font_size_mm)
            if cur_chars and (cur_width + cw > max_width_mm):
                chunks.append("".join(cur_chars))
                cur_chars = [char]
                cur_width = cw
            else:
                cur_chars.append(char)
                cur_width += cw

        if cur_chars:
            chunks.append("".join(cur_chars))
        return chunks

    def wrap(
        self,
        text: str,
        layout: PageLayoutConfig,
        font_size_mm: float = 4.5,
        line_spacing_mm: float = 8.0,
    ) -> List[ExtractedLine]:
        usable_width = layout.page_width_mm - layout.margin_left_mm - layout.margin_right_mm
        usable_height = layout.page_height_mm - layout.margin_top_mm - layout.margin_bottom_mm

        if usable_width <= 0.0:
            raise ValueError(f"Page margins are too wide: usable width is only {usable_width:.1f} mm.")
        if usable_height <= 0.0:
            raise ValueError(f"Page margins are too tall: usable height is only {usable_height:.1f} mm.")

        if not text:
            return []

        normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
        raw_paragraphs = normalized_text.split("\n")

        extracted_lines: List[ExtractedLine] = []
        current_y = layout.margin_top_mm + font_size_mm  # First baseline
        line_num = 1
        space_width_mm = max(1.0, min(self.word_spacing_mm, font_size_mm * 0.55))
        max_x_end = layout.page_width_mm - layout.margin_right_mm

        for para in raw_paragraphs:
            stripped = para.strip()
            if not stripped:
                # Paragraph break
                current_y += line_spacing_mm * 0.8
                continue

            words = stripped.split()
            current_line_words: List[str] = []
            current_line_width = 0.0

            for word in words:
                w_width = self.measure_word_width(word, font_size_mm)

                # Check if word is oversized for the entire usable line width
                if w_width > usable_width:
                    # Flush pending words on current line
                    if current_line_words:
                        line_text = " ".join(current_line_words)
                        clamped_end = min(max_x_end, layout.margin_left_mm + current_line_width)
                        extracted_lines.append(
                            ExtractedLine(
                                line_number=line_num,
                                text=line_text,
                                y_position_mm=round(current_y, 3),
                                x_start_mm=round(layout.margin_left_mm, 3),
                                x_end_mm=round(clamped_end, 3),
                            )
                        )
                        line_num += 1
                        current_y += line_spacing_mm
                        current_line_words = []
                        current_line_width = 0.0

                    # Chunk oversized word
                    chunks = self.chunk_oversized_word(word, usable_width, font_size_mm)
                    for c_idx, chunk in enumerate(chunks):
                        c_width = self.measure_word_width(chunk, font_size_mm)
                        if c_idx < len(chunks) - 1:
                            clamped_end = min(max_x_end, layout.margin_left_mm + c_width)
                            extracted_lines.append(
                                ExtractedLine(
                                    line_number=line_num,
                                    text=chunk,
                                    y_position_mm=round(current_y, 3),
                                    x_start_mm=round(layout.margin_left_mm, 3),
                                    x_end_mm=round(clamped_end, 3),
                                )
                            )
                            line_num += 1
                            current_y += line_spacing_mm
                        else:
                            current_line_words = [chunk]
                            current_line_width = c_width
                    continue

                # Normal word: check if it fits on the current line
                if not current_line_words:
                    tentative_width = w_width
                else:
                    tentative_width = current_line_width + space_width_mm + w_width

                if tentative_width <= usable_width:
                    current_line_words.append(word)
                    current_line_width = tentative_width
                else:
                    # Flush line and wrap to next
                    line_text = " ".join(current_line_words)
                    clamped_end = min(max_x_end, layout.margin_left_mm + current_line_width)
                    extracted_lines.append(
                        ExtractedLine(
                            line_number=line_num,
                            text=line_text,
                            y_position_mm=round(current_y, 3),
                            x_start_mm=round(layout.margin_left_mm, 3),
                            x_end_mm=round(clamped_end, 3),
                        )
                    )
                    line_num += 1
                    current_y += line_spacing_mm

                    current_line_words = [word]
                    current_line_width = w_width

            # Flush end of paragraph
            if current_line_words:
                line_text = " ".join(current_line_words)
                clamped_end = min(max_x_end, layout.margin_left_mm + current_line_width)
                extracted_lines.append(
                    ExtractedLine(
                        line_number=line_num,
                        text=line_text,
                        y_position_mm=round(current_y, 3),
                        x_start_mm=round(layout.margin_left_mm, 3),
                        x_end_mm=round(clamped_end, 3),
                    )
                )
                line_num += 1
                current_y += line_spacing_mm

        return extracted_lines


class DocumentProcessor:
    """
    Parses and tokenizes input document text, manages proportional page-envelope
    negotiation, and performs boundary-clamped greedy word wrapping within the physical
    millimeter boundaries of the page.
    """

    def __init__(self, font_family: str = "hershey_simplex"):
        self.font_family = font_family
        self.wrapper = BoundaryClampedWordWrapper(font_family=font_family)
        self.envelope_negotiator = PageEnvelopeNegotiator()

    def negotiate_envelope(
        self,
        source_width_mm: float,
        source_height_mm: float,
        target_layout: Optional[PageLayoutConfig] = None,
        bed_width_mm: Optional[float] = None,
        bed_height_mm: Optional[float] = None,
        auto_orient: bool = True,
        fit_mode: str = "contain",
    ) -> NegotiatedEnvelopeResult:
        """
        Negotiates proportional page envelope fitting incoming document dimensions
        to target bed/paper bounds without clipping, overflowing, or non-uniform distortion.
        """
        return self.envelope_negotiator.negotiate(
            source_width_mm=source_width_mm,
            source_height_mm=source_height_mm,
            target_layout=target_layout,
            bed_width_mm=bed_width_mm,
            bed_height_mm=bed_height_mm,
            auto_orient=auto_orient,
            fit_mode=fit_mode,
        )

    def process(
        self,
        doc_input: DocumentInput,
        font_size_mm: float = 4.5,
        line_spacing_mm: float = 8.0,
        font_family: Optional[str] = None,
    ) -> ExtractedContent:
        layout = doc_input.layout
        wrapper = self.wrapper
        if font_family and font_family != self.font_family:
            wrapper = BoundaryClampedWordWrapper(font_family=font_family)

        lines = wrapper.wrap(
            text=doc_input.text,
            layout=layout,
            font_size_mm=font_size_mm,
            line_spacing_mm=line_spacing_mm,
        )

        normalized_text = doc_input.text.replace("\r\n", "\n").replace("\r", "\n")
        raw_paragraphs = normalized_text.split("\n")
        total_words = sum(len(p.strip().split()) for p in raw_paragraphs if p.strip())

        return ExtractedContent(
            lines=lines,
            total_lines=len(lines),
            word_count=total_words,
            layout=layout,
        )
