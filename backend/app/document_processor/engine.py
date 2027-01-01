import os
import re
from pathlib import Path
from typing import Optional, List, Tuple, Set
from app.models.document_schemas import (
    DocumentMetadata,
    IntermediateDocument,
    DocumentPage,
    DocumentExtractRequest,
    SourceType,
)
from app.document_processor.intermediate_store import IntermediateStore
from app.document_processor.pdf_parser import PdfParser
from app.document_processor.docx_parser import DocxParser
from app.document_processor.txt_parser import TxtParser
from app.document_processor.image_parser import ImageParser
from app.document_processor.ocr_helper import OcrService


class UnsupportedFormatError(ValueError):
    """Raised when an uploaded file uses an unsupported extension."""


class FileTooLargeError(ValueError):
    """Raised when an uploaded file exceeds the configured size limit."""


class DocumentProcessingEngine:
    """
    Unified engine managing document ingestion, routing to format-specific
    parsers, intermediate document generation, and persistence.
    """

    ALLOWED_EXTENSIONS: Set[str] = {
        ".pdf", ".docx", ".txt", ".md",
        ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp",
    }
    MAX_UPLOAD_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB

    def __init__(self, store: Optional[IntermediateStore] = None):
        self.store = store or IntermediateStore()
        self.pdf_parser = PdfParser()
        self.docx_parser = DocxParser()
        self.txt_parser = TxtParser()
        self.image_parser = ImageParser()

    def detect_source_type(self, filename: str) -> SourceType:
        ext = Path(filename or "").suffix.lower()
        if ext == ".pdf":
            return "pdf"
        elif ext == ".docx":
            return "docx"
        elif ext in [".txt", ".md"]:
            return "txt"
        elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"]:
            return "image"
        elif ext == ".doc":
            raise UnsupportedFormatError(
                "Legacy binary '.doc' format is not supported. Please save as '.docx' or '.pdf' and re-upload."
            )
        elif ext == ".rtf":
            raise UnsupportedFormatError(
                "'.rtf' format is not supported directly. Please convert to '.docx', '.pdf', or '.txt' and re-upload."
            )
        raise UnsupportedFormatError(
            f"Unsupported file format '{ext or '(none)'}'. Supported formats: PDF, DOCX, TXT, MD, PNG, JPG, JPEG, BMP, TIFF, WEBP."
        )

    @staticmethod
    def _compute_stats(pages: List[DocumentPage]) -> Tuple[int, int, int]:
        """Returns (total_words, total_characters, non_text_elements_count)."""
        total_words = 0
        total_chars = 0
        visual_count = 0
        for page in pages:
            for elem in page.elements:
                if hasattr(elem, "content"):
                    text = getattr(elem, "content", "") or ""
                    total_words += len(text.split())
                    total_chars += len(text)
                elif hasattr(elem, "items"):
                    items = getattr(elem, "items", []) or []
                    text = " ".join(items)
                    total_words += len(text.split())
                    total_chars += len(text)
                elif hasattr(elem, "rows"):
                    headers = getattr(elem, "headers", []) or []
                    rows = getattr(elem, "rows", []) or []
                    parts = list(headers) + [" ".join(r) for r in rows]
                    text = " ".join(p for p in parts if p)
                    total_words += len(text.split())
                    total_chars += len(text)
                elif getattr(elem, "type", None) in ("image", "diagram"):
                    visual_count += 1
        return total_words, total_chars, visual_count

    def handle_upload(self, filename: str, content: bytes, doc_id: Optional[str] = None) -> DocumentMetadata:
        safe_name = Path(filename or "upload").name
        source_type = self.detect_source_type(safe_name)
        if not content:
            raise ValueError("Uploaded file is empty (0 bytes).")
        if len(content) > self.MAX_UPLOAD_SIZE_BYTES:
            limit_mb = self.MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
            raise FileTooLargeError(
                f"File '{safe_name}' exceeds maximum allowed upload size of {limit_mb} MB."
            )
        metadata, _ = self.store.save_upload(safe_name, content, source_type, doc_id=doc_id)
        return metadata

    def handle_paste(self, title: str, text: str) -> DocumentMetadata:
        if not text or not text.strip():
            raise ValueError("Pasted text cannot be empty.")
        clean_title = re.sub(r"[^A-Za-z0-9._-]+", "_", (title or "Pasted_Text").strip()).strip("_") or "Pasted_Text"
        if clean_title.lower().endswith(".txt"):
            filename = clean_title
        else:
            filename = f"{clean_title}.txt"
        content_bytes = text.encode("utf-8")
        if len(content_bytes) > self.MAX_UPLOAD_SIZE_BYTES:
            limit_mb = self.MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
            raise FileTooLargeError(f"Pasted text exceeds maximum allowed size of {limit_mb} MB.")
        metadata, _ = self.store.save_upload(filename, content_bytes, source_type="pasted")
        return metadata

    def extract(self, doc_id: str, request: Optional[DocumentExtractRequest] = None) -> IntermediateDocument:
        req = request or DocumentExtractRequest()
        metadata = self.store.get_metadata(doc_id)
        if not metadata:
            raise ValueError(f"Document with ID {doc_id} not found.")

        raw_path = self.store.get_raw_file_path(doc_id)
        if not raw_path or not raw_path.exists():
            raise FileNotFoundError(f"Raw file for document {doc_id} not found.")

        doc_dir = self.store._get_doc_dir(doc_id)
        assets_dir = doc_dir / "assets"
        assets_dir.mkdir(exist_ok=True)

        pages: List[DocumentPage] = []
        ocr_applied = False
        ocr_needed = False

        try:
            metadata.status = "extracting"
            self.store.save_metadata(metadata)

            if metadata.source_type == "pdf":
                pages = self.pdf_parser.parse(raw_path, assets_dir, ocr_mode=req.ocr_mode)
                any_scanned = any(p.has_scanned_content for p in pages)
                if req.ocr_mode == "skip":
                    ocr_applied = False
                    ocr_needed = any_scanned
                elif any_scanned:
                    ocr_avail = OcrService.is_available()
                    ocr_applied = ocr_avail
                    ocr_needed = not ocr_avail
                else:
                    ocr_applied = False
                    ocr_needed = False

            elif metadata.source_type == "docx":
                pages = self.docx_parser.parse(raw_path, assets_dir)

            elif metadata.source_type in ["txt", "pasted"]:
                pages = self.txt_parser.parse_file(raw_path)

            elif metadata.source_type == "image":
                pages = self.image_parser.parse(raw_path, assets_dir)
                ocr_avail = OcrService.is_available()
                ocr_applied = ocr_avail
                ocr_needed = not ocr_avail

            else:
                raise UnsupportedFormatError(f"Unsupported source type: {metadata.source_type}")

            # Compute statistics (including table headers)
            total_words, total_chars, visual_count = self._compute_stats(pages)

            # Check OCR & empty extraction status consistency
            if metadata.source_type == "image" and not ocr_applied:
                metadata.status = "warning"
                metadata.warning_message = "OCR engine is unavailable. Graphic asset preserved for manual review."
            elif ocr_applied and total_words == 0 and total_chars == 0:
                if metadata.source_type == "pdf":
                    ocr_needed = True
                metadata.status = "warning"
                metadata.warning_message = "OCR applied but no text was detected. Check image quality or contrast."
            elif ocr_needed and total_words == 0 and total_chars == 0:
                metadata.status = "warning"
                metadata.warning_message = "Scanned content detected, but OCR was skipped or unavailable."
            elif total_words == 0 and total_chars == 0 and visual_count == 0:
                metadata.status = "warning"
                metadata.warning_message = "No extractable text or visual content was found in this document."
            else:
                metadata.status = "ready"
                metadata.warning_message = None

            metadata.page_count = len(pages)
            metadata.total_words = total_words
            metadata.total_characters = total_chars
            metadata.ocr_applied = ocr_applied
            metadata.ocr_needed = ocr_needed
            metadata.error_message = None

            intermediate_doc = IntermediateDocument(
                document_id=doc_id,
                filename=metadata.filename,
                source_type=metadata.source_type,
                metadata=metadata,
                pages=pages,
            )

            self.store.save_intermediate(intermediate_doc)
            return intermediate_doc

        except Exception as e:
            metadata.status = "error"
            metadata.error_message = str(e)
            self.store.save_metadata(metadata)
            raise

    def update_content(self, doc_id: str, pages: List[DocumentPage]) -> IntermediateDocument:
        int_doc = self.store.get_intermediate(doc_id)
        if not int_doc:
            raise ValueError(f"Document {doc_id} not found.")

        int_doc.pages = pages
        total_words, total_chars, _ = self._compute_stats(pages)

        int_doc.metadata.total_words = total_words
        int_doc.metadata.total_characters = total_chars
        int_doc.metadata.page_count = len(pages)
        if total_words > 0 and int_doc.metadata.status == "warning":
            int_doc.metadata.status = "ready"
            int_doc.metadata.warning_message = None

        self.store.save_intermediate(int_doc)
        return int_doc
