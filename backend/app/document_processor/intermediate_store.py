import os
import re
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Tuple
from app.core.config import STORAGE_DIR
from app.models.document_schemas import (
    DocumentMetadata,
    IntermediateDocument,
    SourceType,
)

DOCUMENTS_DIR = STORAGE_DIR / "documents"
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

class IntermediateStore:
    """
    Filesystem storage for uploaded raw documents, extracted assets,
    metadata, and intermediate JSON representations.
    """

    def __init__(self, base_dir: Path = DOCUMENTS_DIR):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _get_doc_dir(self, doc_id: str) -> Path:
        if not doc_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", doc_id):
            raise ValueError(f"Invalid document ID: '{doc_id}'")
        return self.base_dir / doc_id

    def save_upload(
        self, filename: str, content: bytes, source_type: SourceType, doc_id: Optional[str] = None
    ) -> Tuple[DocumentMetadata, Path]:
        if not doc_id:
            doc_id = f"DOC_{uuid.uuid4().hex[:10].upper()}"

        doc_dir = self._get_doc_dir(doc_id)
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / "assets").mkdir(exist_ok=True)

        ext = Path(filename).suffix
        if not ext and source_type == "txt":
            ext = ".txt"
        elif not ext and source_type == "pasted":
            ext = ".txt"

        raw_file_path = doc_dir / f"raw{ext}"
        with open(raw_file_path, "wb") as f:
            f.write(content)

        metadata = DocumentMetadata(
            document_id=doc_id,
            filename=filename,
            source_type=source_type,
            file_size_bytes=len(content),
            created_at=datetime.now(timezone.utc).isoformat(),
            page_count=1,
            total_words=0,
            total_characters=0,
            ocr_applied=False,
            ocr_needed=False,
            status="uploaded",
        )

        self.save_metadata(metadata)
        return metadata, raw_file_path

    def save_metadata(self, metadata: DocumentMetadata):
        doc_dir = self._get_doc_dir(metadata.document_id)
        doc_dir.mkdir(parents=True, exist_ok=True)
        with open(doc_dir / "metadata.json", "w", encoding="utf-8") as f:
            f.write(metadata.model_dump_json(indent=2))

    def get_metadata(self, doc_id: str) -> Optional[DocumentMetadata]:
        meta_file = self._get_doc_dir(doc_id) / "metadata.json"
        if not meta_file.exists():
            return None
        return DocumentMetadata.model_validate_json(meta_file.read_bytes())

    def save_intermediate(self, doc: IntermediateDocument):
        doc_dir = self._get_doc_dir(doc.document_id)
        doc_dir.mkdir(parents=True, exist_ok=True)
        with open(doc_dir / "intermediate.json", "w", encoding="utf-8") as f:
            f.write(doc.model_dump_json(indent=2))
        # Update metadata as well
        self.save_metadata(doc.metadata)

    def get_intermediate(self, doc_id: str) -> Optional[IntermediateDocument]:
        int_file = self._get_doc_dir(doc_id) / "intermediate.json"
        if not int_file.exists():
            return None
        with open(int_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return IntermediateDocument(**data)

    def get_raw_file_path(self, doc_id: str) -> Optional[Path]:
        doc_dir = self._get_doc_dir(doc_id)
        if not doc_dir.exists():
            return None
        for f in doc_dir.iterdir():
            if f.name.startswith("raw."):
                return f
        return None

    def delete_document(self, doc_id: str) -> bool:
        doc_dir = self._get_doc_dir(doc_id)
        if doc_dir.exists():
            shutil.rmtree(doc_dir, ignore_errors=True)
            return True
        return False

    def list_documents(self) -> List[DocumentMetadata]:
        docs: List[DocumentMetadata] = []
        for d in self.base_dir.iterdir():
            if d.is_dir():
                meta = self.get_metadata(d.name)
                if meta:
                    docs.append(meta)
        return sorted(docs, key=lambda m: m.created_at, reverse=True)
