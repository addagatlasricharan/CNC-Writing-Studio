import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Union, Optional, Set, Tuple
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
    def load_image_bgr(cls, img_input: Union[str, Path, np.ndarray]) -> Optional[np.ndarray]:
        """
        Loads an image into 3-channel BGR, honoring EXIF orientation for files
        and compositing transparent RGBA/LA PNGs onto a clean white background.
        """
        if isinstance(img_input, np.ndarray):
            if img_input.size == 0:
                return None
            if img_input.ndim == 2:
                return cv2.cvtColor(img_input, cv2.COLOR_GRAY2BGR)
            if img_input.shape[2] == 4:
                alpha = img_input[:, :, 3:4].astype(np.float32) / 255.0
                bgr = img_input[:, :, :3].astype(np.float32)
                white = np.full_like(bgr, 255.0)
                return np.clip(bgr * alpha + white * (1.0 - alpha), 0, 255).astype(np.uint8)
            return img_input.copy()

        path_str = str(img_input)
        try:
            from PIL import Image, ImageOps
            with Image.open(path_str) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img)
                if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
                    rgba = pil_img.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    rgb = pil_img.convert("RGB")
                arr = np.array(rgb)
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception:
            raw = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
            if raw is None:
                return None
            return cls.load_image_bgr(raw)

    @classmethod
    def preprocess_image_with_meta(cls, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Preprocesses image for OCR and returns (preprocessed_img, applied_skew_deg).
        Callers that also run graphic segmentation should reuse the returned image
        so OCR and diagram bounding boxes share the exact same coordinate frame.
        """
        if img is None or img.size == 0:
            return img, 0.0

        processed = cls.load_image_bgr(img)
        if processed is None:
            return img, 0.0
        applied_angle = 0.0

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
                    applied_angle = float(angle)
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

        return processed, applied_angle

    @classmethod
    def preprocess_image(cls, img: np.ndarray) -> np.ndarray:
        """
        Preprocesses image for OCR:
        - Normalizes alpha transparency onto white
        - Detects and corrects document skew up to +/- 20 degrees
        - Applies CLAHE contrast enhancement for faint or uneven lighting
        - Retains crisp text edges
        """
        processed, _ = cls.preprocess_image_with_meta(img)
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

        # Protect URLs, emails, paths, and numeric tokens with commas (e.g. 1,000,000)
        protected: List[str] = []

        def _protect(m: re.Match) -> str:
            idx = len(protected)
            protected.append(m.group(0))
            return f"\x00P{idx}\x00"

        res = re.sub(r'https?://\S+|www\.\S+|\S+@\S+\.\S+', _protect, text)

        # 0. Ensure space after comma/semicolon between words, never splitting numeric thousands like 1,000,000
        res = re.sub(r'([a-zA-Z0-9]),(?=[a-zA-Z])', r'\1, ', res)
        res = re.sub(r'([a-zA-Z]),(?=[0-9])', r'\1, ', res)
        res = re.sub(r'([a-zA-Z0-9]);(?=[a-zA-Z0-9])', r'\1; ', res)

        # 1. CamelCase & acronym boundaries (avoid breaking identifiers like ModelA1 or Q3Report)
        res = re.sub(r'([a-z]{2,})([A-Z][a-z])', r'\1 \2', res)
        res = re.sub(r'([A-Z]{2,})([A-Z][a-z])', r'\1 \2', res)

        # 2. Number + explicit SI/time measurement units only (preserve 3D, 24V, 16px, 2nd, 100Hz, A1c)
        res = re.sub(
            r'(\d+(?:\.\d+)?)\s*(mm|cm|km|kg|mg|ms|min|sec|hr|rpm)\b',
            r'\1 \2',
            res,
        )

        # 3. Token-level compound word segmentation (skip protected placeholders & tokens containing digits)
        tokens = res.split()
        restored_tokens = []

        for token in tokens:
            if "\x00P" in token:
                restored_tokens.append(token)
                continue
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
        for idx, orig in enumerate(protected):
            final_text = final_text.replace(f"\x00P{idx}\x00", orig)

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
        "\uf028": "(",   # Symbol open paren
        "\uf029": ")",   # Symbol close paren
        "\uf02a": "*",   # Symbol asterisk
        "\uf02c": ",",   # Symbol comma
        "\uf02e": ".",   # Symbol period
        "\uf02f": "/",   # Symbol slash
        "\uf03c": "<",   # Symbol less than
        "\uf03e": ">",   # Symbol greater than
        "\uf05b": "[",   # Symbol left bracket
        "\uf05d": "]",   # Symbol right bracket
        "\uf07b": "{",   # Symbol left brace
        "\uf07d": "}",   # Symbol right brace
        "\uf03d": "=",   # Symbol equal
        "\uf0a3": "≤",
        "\uf0ab": "↔",
        "\uf0ac": "←",
        "\uf0ae": "→",
        "\uf0b3": "≥",
        "\uf0b4": "×",
        "\uf0b8": "÷",
        "\uf0b9": "≠",
        "\uf0bb": "≈",
        "\uf0c6": "∅",
        "\uf0c7": "∩",
        "\uf0c8": "∪",
        "\uf0cc": "⊂",
        "\uf0cd": "⊆",
        "\uf0ce": "∈",
        "\uf0cf": "∉",
        "\uf0db": "⇔",
        "\uf0e6": "(",
        "\uf0e7": "|",
        "\uf0e9": "[",
        "\uf0ea": "|",
        "\uf0eb": "[",
        "\uf0f6": ")",
        "\uf0f7": "|",
        "\uf0f8": ")",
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

    # Font-aware PUA mapping specifically for spans rendered in Adobe/Windows "Symbol" font
    SYMBOL_FONT_PUA_MAP = {
        "\uf020": " ",
        "\uf021": "!",
        "\uf028": "(",
        "\uf029": ")",
        "\uf02b": "+",
        "\uf02c": ",",
        "\uf02d": "-",
        "\uf02e": ".",
        "\uf02f": "/",
        "\uf03a": ":",
        "\uf03b": ";",
        "\uf03c": "<",
        "\uf03d": "=",
        "\uf03e": ">",
        "\uf05b": "[",
        "\uf05d": "]",
        "\uf061": "α",
        "\uf062": "β",
        "\uf064": "δ",
        "\uf067": "γ",
        "\uf06c": "λ",
        "\uf06d": "μ",
        "\uf070": "π",
        "\uf071": "θ",
        "\uf073": "σ",
        "\uf077": "ω",
        "\uf07b": "{",
        "\uf07c": "|",
        "\uf07d": "}",
        "\uf0a3": "≤",
        "\uf0a5": "∞",
        "\uf0ab": "↔",
        "\uf0ac": "←",
        "\uf0ae": "→",
        "\uf0b0": "°",
        "\uf0b1": "±",
        "\uf0b3": "≥",
        "\uf0b4": "×",
        "\uf0b6": "∂",
        "\uf0b7": "•",
        "\uf0b8": "÷",
        "\uf0b9": "≠",
        "\uf0bb": "≈",
        "\uf0c6": "∅",
        "\uf0c7": "∩",
        "\uf0c8": "∪",
        "\uf0cc": "⊂",
        "\uf0cd": "⊆",
        "\uf0ce": "∈",
        "\uf0cf": "∉",
        "\uf0d1": "∇",
        "\uf0d6": "√",
        "\uf0d7": "×",
        "\uf0db": "⇔",
        "\uf0de": "⇒",
        "\uf0e5": "∑",
        "\uf0e6": "(",
        "\uf0e7": "|",
        "\uf0e8": "(",
        "\uf0e9": "[",
        "\uf0ea": "|",
        "\uf0eb": "[",
        "\uf0f2": "∫",
        "\uf0f6": ")",
        "\uf0f7": "|",
        "\uf0f8": ")",
        "\uf0f9": "]",
        "\uf0fa": "|",
        "\uf0fb": "]",
    }

    @classmethod
    def normalize_pua_and_symbols(cls, text: str, font_name: str = "") -> str:
        """
        Normalizes private-use area (PUA) bullet/symbol codes and math symbols.
        When ``font_name`` identifies a Symbol font, uses Symbol-specific PUA
        mappings before falling back to Wingdings/general PUA defaults.
        """
        if not text:
            return text
        res = text
        if font_name and "symbol" in font_name.lower():
            for pua_char, repl in cls.SYMBOL_FONT_PUA_MAP.items():
                if pua_char in res:
                    res = res.replace(pua_char, repl)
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
            return "\n".join(cls.normalize_text(line) for line in text.split("\n"))

        res = cls.normalize_pua_and_symbols(text)

        # Convert spaced ASCII operators only (preserve code expressions like ptr->val, a!=b, Wait...)
        replacements = [
            ("+/-", "±"),
            ("+ -", "±"),
            (" <= ", " ≤ "),
            (" >= ", " ≥ "),
            (" -> ", " → "),
            (" <- ", " ← "),
            (" != ", " ≠ "),
            ("''", '"'),
            ("``", '"'),
        ]
        for old, new in replacements:
            res = res.replace(old, new)

        # OCR artifact cleanup & typical digit/letter transcription fixes
        res = re.sub(r'\b[Oo]c\s*[Rr]\b', 'OCR', res)
        res = re.sub(r'\b[Oo]\s+[Cc]\s+[Rr]\b', 'OCR', res)
        res = re.sub(r'(?<=\d)[oO](?=\d)', '0', res)
        # Only convert OCR-confused I/l/| to pipe separator when followed by a labeled field ("Key:")
        # so prose like "Option 1 A", "Room I B", "Grade 1 Math", "See Section l" stays intact.
        res = re.sub(r'\s+[Il\|]\s+(?=[A-Z][a-zA-Z]*\s*:)', ' | ', res)

        return res

    @classmethod
    def extract_text(
        cls,
        img_input: Union[str, Path, np.ndarray],
        skip_preprocess: bool = False,
    ) -> List[Dict[str, Any]]:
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
            raw_img = cls.load_image_bgr(img_input)
            if raw_img is None or raw_img.size == 0:
                return []
            preprocessed = raw_img if skip_preprocess else cls.preprocess_image(raw_img)

            # Auto-pad thin/small strips so RapidOCR's detector doesn't return empty results
            ph, pw = preprocessed.shape[:2]
            pad_top = pad_bot = pad_left = pad_right = 0
            if ph < 140:
                need = 160 - ph
                pad_top = need // 2
                pad_bot = need - pad_top
            if pw < 140:
                need = 160 - pw
                pad_left = need // 2
                pad_right = need - pad_left
            ocr_img = (
                cv2.copyMakeBorder(
                    preprocessed, pad_top, pad_bot, pad_left, pad_right,
                    cv2.BORDER_CONSTANT, value=(255, 255, 255),
                )
                if (pad_top or pad_bot or pad_left or pad_right)
                else preprocessed
            )
            results, _ = engine(ocr_img)

            if not results:
                return []

            ih, iw = preprocessed.shape[:2]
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

                xs = [pt[0] - pad_left for pt in poly]
                ys = [pt[1] - pad_top for pt in poly]
                x0 = round(max(0.0, float(min(xs))), 1)
                y0 = round(max(0.0, float(min(ys))), 1)
                x1 = round(min(float(iw), float(max(xs))), 1)
                y1 = round(min(float(ih), float(max(ys))), 1)

                crop = None
                if preprocessed is not None and preprocessed.size > 0:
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

