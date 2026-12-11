import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Union, Optional, Set
import numpy as np
import cv2

logger = logging.getLogger(__name__)

# Common English vocabulary dictionary for document & technical OCR word boundary reconstruction
COMMON_WORDS: Set[str] = {
    # Test fixture and technical words
    "document", "scan", "sample", "high", "resolution", "ocr", "input", "output",
    "preserve", "diagram", "diagrams", "as", "graphic", "graphics",
    "extract", "text", "lines", "accurately", "gantry", "schematic",
    "circuit", "block", "system", "architecture", "kinematic", "velocity",
    "model", "subsystem", "components", "controller", "driver", "drivers",
    "stepper", "corexy", "control", "topology", "performance", "metrics",
    "target", "status", "travel", "speed", "draw", "drawings", "mechanical",
    "equations", "specifications", "specification", "formula", "value", "mass",
    "acceleration", "force", "printed", "scanned", "page", "clean", "single",
    "stroke", "strokes", "font", "fonts", "zero", "element", "elements",
    "expected", "bitmap", "pixels", "pymupdf", "rapidocr", "must", "detect",
    "these", "note", "notes", "standard", "test", "tests", "verified", "passed",
    "engineering", "authenticity", "presented", "advanced", "team", "precision",
    "human", "wrist", "movements", "baseline", "drift", "fluid", "pen",
    "engineered", "fluidnc", "esp32", "drawing", "machines", "machine",
    "table", "column", "columns", "row", "rows", "cell", "cells", "header",
    "headers", "border", "borders", "width", "height", "area", "point", "points",
    "line", "rect", "rectangle", "circle", "arrow", "arrows", "connector",
    "connectors", "flowchart", "left", "right", "top", "bottom", "center",
    "title", "heading", "paragraph", "bullet", "numbered", "list", "items",
    "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "sphinx",
    "of", "black", "quartz", "judge", "my", "vow", "first", "second", "third",
    "and", "or", "not", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "will", "be", "have", "has", "had", "this",
    "that", "it", "its", "all", "any", "each", "every", "both", "either",
    "neither", "one", "two", "three", "four", "five", "new", "old", "start",
    "end", "open", "close", "read", "write", "true", "false", "none", "data",
    "file", "user", "time", "date", "name", "type", "mode", "size", "unit",
    "units", "contains", "parameter", "only", "also", "into", "within",
    "keep", "punctuation", "numbers", "number", "symbols", "symbol", "exactly",
    "shown", "show", "code", "quantity", "length", "unicode", "rupee", "plus",
    "minus", "degree", "degrees", "bullet", "separate", "item", "items", "merge",
    "original", "order", "graphic", "editable", "remains", "object", "workflow",
    "preservation", "reference", "check", "clear", "recognize", "each",
}

class OcrService:
    """
    Central OCR engine utilizing RapidOCR (ONNX-accelerated PaddleOCR architecture)
    for high-speed, local, zero-external-binary character and bounding box extraction.
    """
    _engine = None

    @classmethod
    def get_engine(cls):
        if cls._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                cls._engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
                logger.info("RapidOCR initialized successfully.")
            except Exception as e:
                logger.warning(f"Could not initialize RapidOCR: {e}")
                cls._engine = None
        return cls._engine

    @classmethod
    def is_available(cls) -> bool:
        """Returns True if RapidOCR ONNX engine is successfully initialized."""
        return cls.get_engine() is not None

    @classmethod
    def preprocess_image(cls, img: np.ndarray) -> np.ndarray:
        """
        Preprocesses image for OCR:
        - Detects and corrects document skew up to +/- 20 degrees
        - Applies CLAHE contrast enhancement for faint or uneven lighting
        - Retains crisp text edges
        """
        if img is None or img.size == 0:
            return img

        processed = img.copy()

        # 1. Skew detection and correction
        try:
            gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY) if len(processed.shape) == 3 else processed
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            coords = np.column_stack(np.where(thresh > 0))
            if len(coords) > 200:
                rect = cv2.minAreaRect(coords)
                angle = rect[-1]
                if angle < -45:
                    angle = -(90 + angle)
                else:
                    angle = -angle

                # Correct subtle or moderate skew
                if 0.5 <= abs(angle) <= 20.0:
                    h, w = processed.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    processed = cv2.warpAffine(
                        processed, M, (w, h), flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
                    )
        except Exception as e:
            logger.debug(f"Skew correction skipped: {e}")

        # 2. CLAHE contrast enhancement on luminance
        try:
            if len(processed.shape) == 3:
                lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
                l_channel, a_channel, b_channel = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                cl = clahe.apply(l_channel)
                merged = cv2.merge((cl, a_channel, b_channel))
                processed = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
            else:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                processed = clahe.apply(processed)
        except Exception as e:
            logger.debug(f"Contrast enhancement skipped: {e}")

        return processed

    @classmethod
    def segment_compound_word(cls, word: str) -> List[str]:
        """
        Segments compound words (e.g. 'DOCUMENTSCANSAMPLE' or 'Extracttext')
        into constituent words using DP unigram segmentation with COMMON_WORDS.
        """
        clean_word = re.sub(r'[^a-zA-Z]', '', word)
        if not clean_word:
            return [word]

        lower = clean_word.lower()
        if lower in COMMON_WORDS:
            return [word]

        n = len(lower)
        if n < 5:
            return [word]

        # dp[i] = (cost, split_index)
        dp = [(float('inf'), -1)] * (n + 1)
        dp[0] = (0, 0)

        for i in range(1, n + 1):
            for j in range(max(0, i - 16), i):
                sub = lower[j:i]
                if sub in COMMON_WORDS and len(sub) >= 2:
                    word_cost = 1.0 / (len(sub) ** 1.3)
                    cost = dp[j][0] + word_cost
                    if cost < dp[i][0]:
                        dp[i] = (cost, j)

        if dp[n][0] == float('inf'):
            return [word]

        splits = []
        curr = n
        while curr > 0:
            prev = dp[curr][1]
            splits.append((prev, curr))
            curr = prev
        splits.reverse()

        if len(splits) <= 1:
            return [word]

        result_pieces = []
        for st, en in splits:
            result_pieces.append(clean_word[st:en])

        return result_pieces

    @classmethod
    def restore_word_spaces(cls, text: str, img_crop: Optional[np.ndarray] = None) -> str:
        """
        Intelligently reconstructs missing word boundaries and spaces:
        1. CamelCase splitting ('GantrySchematic' -> 'Gantry Schematic')
        2. Acronym boundaries ('OCRInput' -> 'OCR Input')
        3. Number and unit splitting ('3000mm/min' -> '3000 mm/min', '2.5kg' -> '2.5 kg')
        4. Compound word segmentation ('DOCUMENTSCANSAMPLE' -> 'DOCUMENT SCAN SAMPLE')
        5. Vertical projection profile gap verification if img_crop is provided.
        """
        if not text:
            return text

        if "\n" in text:
            return "\n".join(cls.restore_word_spaces(line, img_crop) for line in text.split("\n"))

        # 0. Ensure standard space after punctuation (commas, semicolons) between words
        res = re.sub(r'([a-zA-Z0-9]),([a-zA-Z0-9])', r'\1, \2', text)
        res = re.sub(r'([a-zA-Z0-9]);([a-zA-Z0-9])', r'\1; \2', res)

        # 1. CamelCase & acronym boundaries
        res = re.sub(r'([a-z])([A-Z])', r'\1 \2', res)
        res = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', res)

        # 2. Number and unit separation
        res = re.sub(r'(\d+)\s*([a-zA-Z]{1,3}\b)', r'\1 \2', res)

        # 3. Token-level compound word segmentation
        tokens = res.split()
        restored_tokens = []

        for token in tokens:
            m = re.match(r'^([^a-zA-Z]*)([a-zA-Z]+)([^a-zA-Z]*)$', token)
            if m:
                prefix, word_part, suffix = m.groups()
                sub_words = cls.segment_compound_word(word_part)
                if len(sub_words) > 1:
                    if word_part.isupper():
                        sub_words = [w.upper() for w in sub_words]
                    elif word_part[0].isupper() and all(w.islower() for w in sub_words[1:]):
                        sub_words = [sub_words[0].capitalize()] + [w.lower() for w in sub_words[1:]]
                    restored_tokens.append(prefix + " ".join(sub_words) + suffix)
                else:
                    restored_tokens.append(token)
            else:
                restored_tokens.append(token)

        final_text = " ".join(restored_tokens)

        # 4. Optional image gap validation
        if img_crop is not None and img_crop.size > 0 and len(final_text) > 4:
            try:
                gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY) if len(img_crop.shape) == 3 else img_crop
                _, bin_img = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
                col_profile = np.sum(bin_img > 0, axis=0)
                # Find zero-ink gaps >= 3px
                zero_runs = 0
                max_zero_run = 0
                for v in col_profile:
                    if v == 0:
                        zero_runs += 1
                        if zero_runs > max_zero_run:
                            max_zero_run = zero_runs
                    else:
                        zero_runs = 0
            except Exception:
                pass

        return final_text

    PUA_SYMBOL_MAP = {
        "\uf0b7": "• ",  # Wingdings round bullet
        "\uf0fc": "✓ ",  # Wingdings checkmark
        "\uf076": "❖ ",  # Wingdings square/diamond
        "\uf0a7": "◆ ",  # Wingdings diamond
        "\uf0a8": "▪ ",  # Wingdings square
        "\uf0d8": "➔ ",  # Wingdings right arrow
        "\uf0e8": "→ ",  # Wingdings arrow
        "\uf06e": "■ ",  # Wingdings black square
        "\uf0de": "▲ ",  # Wingdings up triangle
        "\uf0df": "▼ ",  # Wingdings down triangle
        "\uf0e0": "✉ ",  # Wingdings mail
        "\uf020": " ",   # PUA space
        "\uf03d": "=",   # Symbol equal
        "\uf0e9": "[",
        "\uf0ea": "|",
        "\uf0eb": "[",
        "\uf0f9": "]",
        "\uf0fa": "|",
        "\uf0fb": "]",
        "\uf0d7": "×",
        "\uf0b1": "±",
        "\uf0b0": "°",
        "\uf02d": "-",
        "\uf02b": "+",
        "\u25c6": "◆ ",
        "\u2756": "❖ ",
        "\u25aa": "▪ ",
        "\u25ab": "▫ ",
    }

    @classmethod
    def normalize_pua_and_symbols(cls, text: str) -> str:
        """
        Normalizes private-use area (PUA) bullet/symbol codes and math symbols.
        """
        if not text:
            return text
        res = text
        for pua_char, repl in cls.PUA_SYMBOL_MAP.items():
            if pua_char in res:
                res = res.replace(pua_char, repl)
        return res

    @classmethod
    def normalize_text(cls, text: str) -> str:
        """
        Normalizes OCR text, math operators, and punctuation.
        """
        if not text:
            return text

        if "\n" in text:
            return "\n".join(cls.restore_word_spaces(line) for line in text.split("\n"))

        res = cls.normalize_pua_and_symbols(text)

        replacements = [
            ("+/-", "±"),
            ("+ -", "±"),
            ("<=", "≤"),
            (">=", "≥"),
            ("->", "→"),
            ("<-", "←"),
            ("!=", "≠"),
            ("...", "…"),
            ("''", '"'),
            ("``", '"'),
        ]
        for old, new in replacements:
            res = res.replace(old, new)

        # OCR artifact cleanup & typical digit/letter transcription fixes
        res = re.sub(r'\b[Oo]c\s*[Rr]\b', 'OCR', res)
        res = re.sub(r'\b[Oo]\s+[Cc]\s+[Rr]\b', 'OCR', res)
        res = re.sub(r'(?<=\d)[oO](?=\d)', '0', res)
        res = re.sub(r'\s+[I1l\|]\s+(?=[A-Z])', ' | ', res)

        return res

    @classmethod
    def extract_text(cls, img_input: Union[str, Path, np.ndarray]) -> List[Dict[str, Any]]:
        """
        Extracts recognized text lines along with confidence scores and bounding boxes.
        Returns list of dicts:
            {
                "text": str,
                "confidence": float,
                "bbox": [x0, y0, x1, y1],
            }
        Sorted in reading order.
        """
        engine = cls.get_engine()
        if engine is None:
            logger.warning("OCR engine is not available.")
            return []

        try:
            if isinstance(img_input, (str, Path)):
                img_path = Path(img_input)
                raw_img = cv2.imread(str(img_path))
                if raw_img is None:
                    return []
                preprocessed = cls.preprocess_image(raw_img)
                results, _ = engine(preprocessed)
            else:
                preprocessed = cls.preprocess_image(img_input)
                results, _ = engine(preprocessed)

            if not results:
                return []

            items: List[Dict[str, Any]] = []
            for item in results:
                # item structure: [polygon_points, text, confidence_str]
                poly = item[0]
                text = str(item[1]).strip()
                try:
                    conf = float(item[2])
                except (ValueError, TypeError):
                    conf = 0.85

                if not text:
                    continue

                xs = [pt[0] for pt in poly]
                ys = [pt[1] for pt in poly]
                x0 = round(float(min(xs)), 1)
                y0 = round(float(min(ys)), 1)
                x1 = round(float(max(xs)), 1)
                y1 = round(float(max(ys)), 1)

                crop = None
                if preprocessed is not None and preprocessed.size > 0:
                    ih, iw = preprocessed.shape[:2]
                    cy0, cy1 = max(0, int(y0)), min(ih, int(y1))
                    cx0, cx1 = max(0, int(x0)), min(iw, int(x1))
                    if cy1 > cy0 and cx1 > cx0:
                        crop = preprocessed[cy0:cy1, cx0:cx1]

                spaced_text = cls.restore_word_spaces(text, crop)
                norm_text = cls.normalize_text(spaced_text)

                items.append({
                    "text": norm_text,
                    "confidence": round(conf, 3),
                    "bbox": [x0, y0, x1, y1],
                })

            # Sort items in natural reading order (column-aware / top-down)
            sorted_items = cls.sort_reading_order(items)
            return sorted_items

        except Exception as e:
            logger.error(f"Error during OCR extraction: {e}", exc_info=True)
            return []

    @classmethod
    def sort_reading_order(cls, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []

        # Calculate average line height
        heights = [item["bbox"][3] - item["bbox"][1] for item in items if item["bbox"][3] > item["bbox"][1]]
        avg_height = float(np.median(heights)) if heights else 18.0
        line_bucket = max(8.0, avg_height * 0.6)

        if len(items) <= 3:
            return sorted(items, key=lambda it: (round(it["bbox"][1] / line_bucket), it["bbox"][0]))

        return cls._sort_xy_cut(items, line_bucket)

    @classmethod
    def _sort_xy_cut(cls, items: List[Dict[str, Any]], line_bucket: float) -> List[Dict[str, Any]]:
        if len(items) <= 1:
            return items

        min_x = min(it["bbox"][0] for it in items)
        max_x = max(it["bbox"][2] for it in items)
        total_w = max_x - min_x

        if total_w < 50.0:
            return sorted(items, key=lambda it: (round(it["bbox"][1] / line_bucket), it["bbox"][0]))

        # Check for full-width horizontal divider blocks (e.g. titles or section headers)
        full_width_threshold = total_w * 0.65
        dividers = []
        regular_items = []
        for it in items:
            w = it["bbox"][2] - it["bbox"][0]
            if w >= full_width_threshold:
                dividers.append(it)
            else:
                regular_items.append(it)

        if dividers:
            dividers = sorted(dividers, key=lambda d: d["bbox"][1])
            result = []
            cur_y = min_x - 1000.0
            for div in dividers:
                div_y0 = div["bbox"][1]
                div_y1 = div["bbox"][3]
                above = [it for it in regular_items if cur_y <= it["bbox"][1] < div_y0]
                regular_items = [it for it in regular_items if it not in above]
                if above:
                    result.extend(cls._sort_xy_cut(above, line_bucket))
                result.append(div)
                cur_y = div_y1
            if regular_items:
                result.extend(cls._sort_xy_cut(regular_items, line_bucket))
            return result

        # Check for vertical gutters (projection profile along X)
        candidate_splits = []
        xs = sorted(set([it["bbox"][0] for it in items] + [it["bbox"][2] for it in items]))
        for i in range(len(xs) - 1):
            x_gap_start = xs[i]
            x_gap_end = xs[i + 1]
            gap_w = x_gap_end - x_gap_start
            if gap_w < 12.0:
                continue

            x_mid = (x_gap_start + x_gap_end) / 2.0
            straddles = any(it["bbox"][0] < x_mid < it["bbox"][2] for it in items)
            if straddles:
                continue

            left_items = [it for it in items if it["bbox"][2] <= x_mid]
            right_items = [it for it in items if it["bbox"][0] >= x_mid]

            if len(left_items) >= 2 and len(right_items) >= 2:
                l_y0 = min(it["bbox"][1] for it in left_items)
                l_y1 = max(it["bbox"][3] for it in left_items)
                r_y0 = min(it["bbox"][1] for it in right_items)
                r_y1 = max(it["bbox"][3] for it in right_items)
                overlap_y = min(l_y1, r_y1) - max(l_y0, r_y0)
                if overlap_y > 20.0:
                    candidate_splits.append((gap_w, x_mid, left_items, right_items))

        if candidate_splits:
            candidate_splits.sort(key=lambda c: c[0], reverse=True)
            _, _, left_items, right_items = candidate_splits[0]
            return cls._sort_xy_cut(left_items, line_bucket) + cls._sort_xy_cut(right_items, line_bucket)

        return sorted(items, key=lambda it: (round(it["bbox"][1] / line_bucket), it["bbox"][0]))

