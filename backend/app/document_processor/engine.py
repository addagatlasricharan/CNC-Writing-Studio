import os
from pathlib import Path
from typing import Optional, List, Tuple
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

class DocumentProcessingEngine:
    """
    Unified engine managing document ingestion, routing to format-specific
    parsers, intermediate document generation, and persistence.
    """

    def __init__(self, store: Optional[IntermediateStore] = None):
        self.store = store or IntermediateStore()
        self.pdf_parser = PdfParser()
        self.docx_parser = DocxParser()
        self.txt_parser = TxtParser()
        self.image_parser = ImageParser()

    def detect_source_type(self, filename: str) -> SourceType:
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            return "pdf"
        elif ext in [".docx", ".doc"]:
            return "docx"
        elif ext in [".txt", ".md", ".rtf"]:
            return "txt"
        elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"]:
            return "image"
        return "txt"

    def handle_upload(self, filename: str, content: bytes, doc_id: Optional[str] = None) -> DocumentMetadata:
        source_type = self.detect_source_type(filename)
        metadata, _ = self.store.save_upload(filename, content, source_type, doc_id=doc_id)
        return metadata

    def handle_paste(self, title: str, text: str) -> DocumentMetadata:
        filename = f"{title or 'Pasted_Text'}.txt"
        content_bytes = text.encode("utf-8")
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
                ocr_needed = any(p.has_scanned_content for p in pages)
                ocr_applied = (req.ocr_mode in ["auto", "force"] and ocr_needed)

            elif metadata.source_type == "docx":
                pages = self.docx_parser.parse(raw_path, assets_dir)

            elif metadata.source_type in ["txt", "pasted"]:
                pages = self.txt_parser.parse_file(raw_path)

            elif metadata.source_type == "image":
                pages = self.image_parser.parse(raw_path, assets_dir)
                ocr_applied = True
                ocr_needed = False

            else:
                pages = self.txt_parser.parse_file(raw_path)

            # Compute statistics
            total_words = 0
            total_chars = 0
            for page in pages:
                for elem in page.elements:
                    if hasattr(elem, "content"):
                        text = getattr(elem, "content", "")
                        total_words += len(text.split())
                        total_chars += len(text)
                    elif hasattr(elem, "items"):
                        items = getattr(elem, "items", [])
                        text = " ".join(items)
                        total_words += len(text.split())
                        total_chars += len(text)
                    elif hasattr(elem, "rows"):
                        rows = getattr(elem, "rows", [])
                        text = " ".join([" ".join(r) for r in rows])
                        total_words += len(text.split())
                        total_chars += len(text)

            # Check OCR status consistency
            if ocr_applied and total_words == 0 and total_chars == 0:
                metadata.status = "warning"
                metadata.warning_message = "OCR applied but no text was detected. Check image quality or contrast."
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
        # Recount statistics
        total_words = 0
        total_chars = 0
        for page in pages:
            for elem in page.elements:
                if hasattr(elem, "content"):
                    text = getattr(elem, "content", "")
                    total_words += len(text.split())
                    total_chars += len(text)
                elif hasattr(elem, "items"):
                    items = getattr(elem, "items", [])
                    text = " ".join(items)
                    total_words += len(text.split())
                    total_chars += len(text)
                elif hasattr(elem, "rows"):
                    rows = getattr(elem, "rows", [])
                    text = " ".join([" ".join(r) for r in rows])
                    total_words += len(text.split())
                    total_chars += len(text)

        int_doc.metadata.total_words = total_words
        int_doc.metadata.total_characters = total_chars
        int_doc.metadata.page_count = len(pages)
        if total_words > 0 and int_doc.metadata.status == "warning":
            int_doc.metadata.status = "ready"
            int_doc.metadata.warning_message = None

        self.store.save_intermediate(int_doc)
        return int_doc
