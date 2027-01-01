from typing import List, Optional, Dict, Any, Literal, Union, Tuple
from pydantic import BaseModel, Field

# --- Document Element Types ---

ElementType = Literal["heading", "paragraph", "list", "table", "image", "equation", "diagram"]
SourceType = Literal["pdf", "docx", "txt", "image", "pasted"]

class TextFormatting(BaseModel):
    bold: bool = False
    italic: bool = False
    underline: bool = False
    font_name: Optional[str] = None
    font_size_pt: Optional[float] = None
    color: Optional[str] = None
    highlight: Optional[str] = None
    superscript: Optional[bool] = False
    subscript: Optional[bool] = False

class TextRun(BaseModel):
    text: str
    formatting: Optional[TextFormatting] = None

class PositionedSpan(BaseModel):
    text: str
    x0_pt: float
    y0_pt: float
    x1_pt: float
    y1_pt: float
    baseline_pt: float
    font_size_pt: float = 11.0
    bold: bool = False
    italic: bool = False


class PositionedLine(BaseModel):
    text: str
    bbox: List[float]
    baseline_pt: Optional[float] = None
    font_size_pt: Optional[float] = None
    bold: bool = False
    spans: Optional[List[PositionedSpan]] = None


class HeadingElement(BaseModel):
    type: Literal["heading"] = "heading"
    content: str
    level: int = Field(default=1, ge=1, le=6)
    formatting: Optional[TextFormatting] = None
    runs: Optional[List[TextRun]] = None
    bbox: Optional[List[float]] = None  # [x0, y0, x1, y1] in mm or pt
    positioned_lines: Optional[List[PositionedLine]] = None
    ocr_confidence: Optional[float] = None
    ocr_corrected: Optional[bool] = False

class ParagraphElement(BaseModel):
    type: Literal["paragraph"] = "paragraph"
    content: str
    formatting: Optional[TextFormatting] = None
    runs: Optional[List[TextRun]] = None
    bbox: Optional[List[float]] = None
    positioned_lines: Optional[List[PositionedLine]] = None
    ocr_confidence: Optional[float] = None
    ocr_corrected: Optional[bool] = False

class ListElement(BaseModel):
    type: Literal["list"] = "list"
    list_type: Literal["bullet", "numbered"] = "bullet"
    items: List[str] = Field(default_factory=list)
    bbox: Optional[List[float]] = None
    positioned_lines: Optional[List[PositionedLine]] = None
    ocr_confidence: Optional[float] = None
    ocr_corrected: Optional[bool] = False

class TableElement(BaseModel):
    type: Literal["table"] = "table"
    table_id: Optional[str] = None
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    caption: Optional[str] = None
    bbox: Optional[List[float]] = None
    col_widths_pt: Optional[List[float]] = None
    row_heights_pt: Optional[List[float]] = None
    continued_from_previous_page: Optional[bool] = False
    continues_on_next_page: Optional[bool] = False

class ImageElement(BaseModel):
    type: Literal["image"] = "image"
    image_id: str
    file_path: str
    width_mm: Optional[float] = None
    height_mm: Optional[float] = None
    is_diagram: bool = False
    is_inline_symbol: bool = False
    caption: Optional[str] = None
    bbox: Optional[List[float]] = None
    vector_strokes: Optional[List[List[Tuple[float, float]]]] = None
    vectorization_mode: Optional[str] = None

class EquationElement(BaseModel):
    type: Literal["equation"] = "equation"
    content: str
    is_inline: bool = False

class DiagramElement(BaseModel):
    type: Literal["diagram"] = "diagram"
    diagram_id: str
    file_path: str
    description: Optional[str] = None
    width_mm: Optional[float] = None
    height_mm: Optional[float] = None
    bbox: Optional[List[float]] = None
    vector_strokes: Optional[List[List[Tuple[float, float]]]] = None
    vectorization_mode: Optional[str] = None

DocumentElement = Union[
    HeadingElement,
    ParagraphElement,
    ListElement,
    TableElement,
    ImageElement,
    EquationElement,
    DiagramElement,
]

# --- Page & Document Structure ---

class DocumentPage(BaseModel):
    page_number: int = Field(..., ge=1)
    width_pt: float = Field(default=595.32, description="A4 width in points")
    height_pt: float = Field(default=841.92, description="A4 height in points")
    width_mm: float = Field(default=210.0, description="A4 width in mm")
    height_mm: float = Field(default=297.0, description="A4 height in mm")
    elements: List[DocumentElement] = Field(default_factory=list)
    has_scanned_content: bool = False
    text_density: float = 0.0

class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    source_type: SourceType
    file_size_bytes: int
    created_at: str
    page_count: int = 1
    total_words: int = 0
    total_characters: int = 0
    ocr_applied: bool = False
    ocr_needed: bool = False
    status: Literal["uploaded", "extracting", "ready", "warning", "error"] = "uploaded"
    warning_message: Optional[str] = None
    error_message: Optional[str] = None

class IntermediateDocument(BaseModel):
    document_id: str
    filename: str
    source_type: SourceType
    metadata: DocumentMetadata
    pages: List[DocumentPage] = Field(default_factory=list)

# --- API Request & Response Schemas ---

class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    source_type: SourceType
    file_size_bytes: int
    status: str
    message: str

class DocumentExtractRequest(BaseModel):
    ocr_mode: Literal["auto", "force", "skip"] = "auto"
    preserve_images: bool = True
    detect_diagrams: bool = True

class PasteTextInput(BaseModel):
    title: Optional[str] = "Pasted Document"
    text: str

class DocumentContentUpdateRequest(BaseModel):
    pages: List[DocumentPage]
