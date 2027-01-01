import os
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from typing import Optional, List
from app.models.document_schemas import (
    DocumentUploadResponse,
    DocumentMetadata,
    IntermediateDocument,
    DocumentExtractRequest,
    DocumentContentUpdateRequest,
    PasteTextInput,
)
from app.document_processor.engine import (
    DocumentProcessingEngine,
    UnsupportedFormatError,
    FileTooLargeError,
)
from app.document_processor.document_to_plotter import (
    DocumentToPlotterOptions,
    DocumentToPlotterResponse,
    DocumentToPlotterConverter,
)

doc_router = APIRouter(prefix="/v1/documents", tags=["documents"])
engine = DocumentProcessingEngine()

def get_engine() -> DocumentProcessingEngine:
    return engine

@doc_router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: Optional[UploadFile] = File(None),
    pasted_text: Optional[str] = Form(None),
    title: Optional[str] = Form("Document"),
    engine: DocumentProcessingEngine = Depends(get_engine),
):
    """
    Accepts file upload (PDF, DOCX, TXT, PNG/JPG image) or pasted text.
    """
    if file:
        try:
            content = await file.read()
            metadata = await run_in_threadpool(engine.handle_upload, file.filename or "upload", content)
        except FileTooLargeError as e:
            raise HTTPException(status_code=413, detail=str(e))
        except (UnsupportedFormatError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e))
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"Storage failure while saving upload: {str(e)}")
        return DocumentUploadResponse(
            document_id=metadata.document_id,
            filename=metadata.filename,
            source_type=metadata.source_type,
            file_size_bytes=metadata.file_size_bytes,
            status=metadata.status,
            message="Document uploaded successfully. Ready for extraction.",
        )
    elif pasted_text is not None:
        try:
            metadata = await run_in_threadpool(engine.handle_paste, title or "Pasted_Note", pasted_text)
        except FileTooLargeError as e:
            raise HTTPException(status_code=413, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"Storage failure while saving pasted text: {str(e)}")
        return DocumentUploadResponse(
            document_id=metadata.document_id,
            filename=metadata.filename,
            source_type=metadata.source_type,
            file_size_bytes=metadata.file_size_bytes,
            status=metadata.status,
            message="Pasted text received. Ready for extraction.",
        )
    else:
        raise HTTPException(status_code=400, detail="Either a file or pasted_text must be provided.")

@doc_router.post("/load-sample/{sample_name}", response_model=IntermediateDocument)
def load_sample_document(sample_name: str, engine: DocumentProcessingEngine = Depends(get_engine)):
    """
    Loads a built-in test fixture (pdf, docx, txt, or image) and runs extraction.
    """
    from pathlib import Path
    samples_dir = Path(__file__).resolve().parent.parent / "assets" / "samples"
    fallback_dir = Path(__file__).resolve().parent.parent.parent.parent / "tests" / "unit" / "fixtures"
    fixtures_dir = samples_dir if samples_dir.exists() else fallback_dir
    mapping = {
        "pdf": ("sample.pdf", "sample.pdf"),
        "docx": ("sample.docx", "sample.docx"),
        "txt": ("sample.txt", "sample.txt"),
        "image": ("sample_scanned.png", "sample_scanned.png"),
    }
    target = mapping.get(sample_name.lower())
    if not target:
        raise HTTPException(status_code=400, detail=f"Sample '{sample_name}' not found. Available: {list(mapping.keys())}")

    file_path = fixtures_dir / target[0]
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Fixture file {target[0]} not found on disk.")

    with open(file_path, "rb") as f:
        meta = engine.handle_upload(target[1], f.read())

    int_doc = engine.extract(meta.document_id)
    return int_doc

@doc_router.get("", response_model=List[DocumentMetadata])
def list_documents(engine: DocumentProcessingEngine = Depends(get_engine)):
    return engine.store.list_documents()

@doc_router.get("/{doc_id}", response_model=DocumentMetadata)
def get_document(doc_id: str, engine: DocumentProcessingEngine = Depends(get_engine)):
    try:
        meta = engine.store.get_metadata(doc_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not meta:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")
    return meta

@doc_router.get("/{doc_id}/raw")
def get_document_raw(doc_id: str, engine: DocumentProcessingEngine = Depends(get_engine)):
    try:
        path = engine.store.get_raw_file_path(doc_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Raw document file not found.")
    path_str = str(path).lower()
    media_type = "image/png"
    if path_str.endswith(".jpg") or path_str.endswith(".jpeg"):
        media_type = "image/jpeg"
    elif path_str.endswith(".pdf"):
        media_type = "application/pdf"
    elif path_str.endswith(".txt"):
        media_type = "text/plain"
    return FileResponse(path, media_type=media_type)

@doc_router.get("/{doc_id}/pages/{page_number}/preview")
def get_document_page_preview(
    doc_id: str,
    page_number: int,
    engine: DocumentProcessingEngine = Depends(get_engine),
):
    """Renders a crisp PNG preview image of a specific document page for UI split-view."""
    try:
        meta = engine.store.get_metadata(doc_id)
        if not meta:
            raise HTTPException(status_code=404, detail="Document not found")
        raw_path = engine.store.get_raw_file_path(doc_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not raw_path or not os.path.exists(raw_path):
        raise HTTPException(status_code=404, detail="Original file not found")

    if meta.source_type == "image":
        return FileResponse(raw_path)

    if meta.source_type == "pdf":
        import fitz
        doc = fitz.open(raw_path)
        try:
            idx = max(0, min(len(doc) - 1, page_number - 1))
            pix = doc[idx].get_pixmap(dpi=130, alpha=False)
            png_bytes = pix.tobytes("png")
            return Response(content=png_bytes, media_type="image/png")
        finally:
            doc.close()

    raise HTTPException(status_code=400, detail=f"Preview image not supported for source_type '{meta.source_type}'")

@doc_router.post("/{doc_id}/extract", response_model=IntermediateDocument)
def extract_document(
    doc_id: str,
    request: Optional[DocumentExtractRequest] = None,
    engine: DocumentProcessingEngine = Depends(get_engine),
):
    try:
        int_doc = engine.extract(doc_id, request)
        return int_doc
    except ValueError as e:
        msg = str(e)
        if "not found" in msg.lower():
            raise HTTPException(status_code=404, detail=msg)
        if "invalid document id" in msg.lower():
            raise HTTPException(status_code=400, detail=msg)
        raise HTTPException(status_code=422, detail=f"Invalid or corrupted document: {msg}")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Storage failure during extraction: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Extraction failed (file may be corrupted or unreadable): {str(e)}")

@doc_router.get("/{doc_id}/content", response_model=IntermediateDocument)
def get_document_content(doc_id: str, engine: DocumentProcessingEngine = Depends(get_engine)):
    try:
        int_doc = engine.store.get_intermediate(doc_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not int_doc:
        # If not extracted yet, try auto-extracting
        try:
            int_doc = engine.extract(doc_id)
        except ValueError as e:
            if "invalid document id" in str(e).lower():
                raise HTTPException(status_code=400, detail=str(e))
            raise HTTPException(status_code=404, detail=f"Document {doc_id} content not available: {str(e)}")
        except Exception as e:
            raise HTTPException(
                status_code=404,
                detail=f"Document {doc_id} content not available and extraction failed: {str(e)}",
            )
    return int_doc

@doc_router.put("/{doc_id}/content", response_model=IntermediateDocument)
def update_document_content(
    doc_id: str,
    payload: DocumentContentUpdateRequest,
    engine: DocumentProcessingEngine = Depends(get_engine),
):
    try:
        updated = engine.update_content(doc_id, payload.pages)
        return updated
    except ValueError as e:
        if "invalid document id" in str(e).lower():
            raise HTTPException(status_code=400, detail=str(e))
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Update failed: {str(e)}")

@doc_router.delete("/{doc_id}")
def delete_document(doc_id: str, engine: DocumentProcessingEngine = Depends(get_engine)):
    try:
        success = engine.store.delete_document(doc_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not success:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")
    return {"status": "deleted", "document_id": doc_id}

@doc_router.post("/{doc_id}/send-to-plotter", response_model=DocumentToPlotterResponse)
def send_document_to_plotter(
    doc_id: str,
    page_number: int = 1,
    options: Optional[DocumentToPlotterOptions] = None,
    engine: DocumentProcessingEngine = Depends(get_engine),
):
    """
    Directly converts a stored intermediate document page into single-stroke
    vector geometry, SVG, G-code, and toolpath simulation for pen plotting.
    """
    try:
        int_doc = engine.store.get_intermediate(doc_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not int_doc:
        try:
            int_doc = engine.extract(doc_id)
        except ValueError as e:
            if "invalid document id" in str(e).lower():
                raise HTTPException(status_code=400, detail=str(e))
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(
                status_code=404,
                detail=f"Document {doc_id} intermediate structure not found and extraction failed: {str(e)}",
            )

    converter = DocumentToPlotterConverter()
    opts = options or DocumentToPlotterOptions()
    opts.page_number = page_number
    return converter.convert_document(int_doc, opts)

