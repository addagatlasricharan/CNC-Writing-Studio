import base64
import io
from fastapi import APIRouter, HTTPException, Depends, Response
from pydantic import BaseModel
from typing import Dict, Any, Optional

from app.models.schemas import (
    DocumentInput,
    ExtractedContent,
    RenderingOptions,
    RenderedStrokes,
    SVGGenerationOptions,
    SVGOutput,
    MachineSettings,
    GCodeOutput,
    SimulationResult,
    FullPipelineRequest,
    FullPipelineResponse,
    FluidNCSettings,
    FluidNCStatus,
)
from app.document_processor.vectorizer import (
    ImageVectorizer,
    VectorizationConfig,
    VectorizationResult,
)
from app.document_processor.document_to_plotter import (
    DocumentToPlotterOptions,
    DocumentToPlotterResponse,
    DocumentToPlotterConverter,
)
from app.models.document_schemas import IntermediateDocument
from app.document_processor.engine import DocumentProcessingEngine
from app.services.pipeline_manager import PipelineManager

router = APIRouter()
pipeline_manager = PipelineManager()

def get_manager() -> PipelineManager:
    return pipeline_manager

# --- Individual Pipeline Stage Endpoints ---

@router.post("/pipeline/process-document", response_model=ExtractedContent)
def process_document(
    input_data: DocumentInput,
    font_size_mm: float = 4.5,
    line_spacing_mm: float = 8.0,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        return manager.doc_processor.process(input_data, font_size_mm, line_spacing_mm)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class VectorizeImageRequest(BaseModel):
    image_base64: Optional[str] = None
    image_path: Optional[str] = None
    config: Optional[VectorizationConfig] = None

class VectorizeImageResponse(BaseModel):
    result: VectorizationResult
    rendered_strokes: RenderedStrokes

import re
from pathlib import Path
from app.core.config import STORAGE_DIR, WORKSPACE_DIR

_SHARED_DOC_ENGINE = DocumentProcessingEngine()
_ALLOWED_IMAGE_ROOTS = (
    STORAGE_DIR.resolve(),
    (WORKSPACE_DIR / "backend" / "app" / "assets").resolve(),
    (WORKSPACE_DIR / "tests" / "unit" / "fixtures").resolve(),
)
_MAX_RASTER_DIM_MM = 1000.0
_MAX_RASTER_PIXELS = 80_000_000  # ~240 MB RGB cap

def _resolve_allowed_image_path(raw_path: str) -> Path:
    candidate = Path(raw_path).expanduser().resolve()
    if not any(candidate.is_relative_to(root) for root in _ALLOWED_IMAGE_ROOTS):
        raise HTTPException(
            status_code=403,
            detail="image_path is restricted to approved storage/asset directories; use image_base64 for external files.",
        )
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Image file not found.")
    return candidate

@router.post("/pipeline/vectorize-image", response_model=VectorizeImageResponse)
def vectorize_image(
    request: VectorizeImageRequest,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        cfg = request.config or VectorizationConfig()
        vectorizer = ImageVectorizer(cfg)
        if request.image_base64:
            raw_b64 = request.image_base64
            if "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            img_bytes = base64.b64decode(raw_b64)
            result = vectorizer.vectorize(img_bytes, config=cfg)
        elif request.image_path:
            safe_path = _resolve_allowed_image_path(request.image_path)
            result = vectorizer.vectorize(safe_path, config=cfg)
        else:
            raise HTTPException(
                status_code=400,
                detail="Either image_base64 or image_path must be provided."
            )
        rendered = vectorizer.to_rendered_strokes(result, layout=cfg.target_layout)
        return VectorizeImageResponse(result=result, rendered_strokes=rendered)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class RenderStrokesRequest(BaseModel):
    content: ExtractedContent
    options: RenderingOptions

@router.post("/pipeline/render-strokes", response_model=RenderedStrokes)
def render_strokes(
    request: RenderStrokesRequest,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        return manager.stroke_engine.render(request.content, request.options)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class GenerateSVGRequest(BaseModel):
    strokes: RenderedStrokes
    options: SVGGenerationOptions

@router.post("/pipeline/generate-svg", response_model=SVGOutput)
def generate_svg(
    request: GenerateSVGRequest,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        return manager.svg_service.generate(request.strokes, request.options)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class ExportRasterPNGRequest(BaseModel):
    strokes: RenderedStrokes
    dpi: int = 600
    stroke_color: str = "#0284c7"
    stroke_width_mm: float = 0.35
    show_page_bounds: bool = True
    show_margins: bool = True

@router.post("/pipeline/export-raster-png")
def export_raster_png(
    request: ExportRasterPNGRequest,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        from PIL import Image, ImageDraw
        layout = request.strokes.layout
        width = float(layout.page_width_mm)
        height = float(layout.page_height_mm)
        if width <= 0 or height <= 0 or width > _MAX_RASTER_DIM_MM or height > _MAX_RASTER_DIM_MM:
            raise HTTPException(
                status_code=400,
                detail=f"Page dimensions must be between 0 and {_MAX_RASTER_DIM_MM:.0f} mm for raster export.",
            )
        dpi = int(request.dpi)
        if dpi not in (300, 600, 800):
            dpi = 600

        scale = dpi / 25.4
        px_w = max(10, int(round(width * scale)))
        px_h = max(10, int(round(height * scale)))
        if (px_w * px_h) > _MAX_RASTER_PIXELS:
            raise HTTPException(
                status_code=400,
                detail=f"Requested raster ({px_w}x{px_h} px) exceeds safe memory cap ({_MAX_RASTER_PIXELS:,} pixels). Reduce DPI or page size.",
            )

        img = Image.new("RGB", (px_w, px_h), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        # Margin guidelines
        if request.show_margins:
            m_l = int(round(layout.margin_left_mm * scale))
            m_t = int(round(layout.margin_top_mm * scale))
            m_r = int(round((width - layout.margin_right_mm) * scale))
            m_b = int(round((height - layout.margin_bottom_mm) * scale))
            draw.rectangle([m_l, m_t, m_r, m_b], outline=(226, 232, 240), width=max(1, int(round(0.2 * scale))))

        # Draw strokes
        pen_px = max(1, int(round(request.stroke_width_mm * scale)))
        hex_color = request.stroke_color.lstrip('#')
        if len(hex_color) == 6:
            r = int(hex_color[0:2], 16)
            g = int(hex_color[2:4], 16)
            b = int(hex_color[4:6], 16)
            color_tuple = (r, g, b)
        else:
            color_tuple = (2, 132, 199)

        for stroke in request.strokes.strokes:
            if len(stroke) < 2:
                continue
            pixel_pts = [(int(round(pt[0] * scale)), int(round(pt[1] * scale))) for pt in stroke]
            draw.line(pixel_pts, fill=color_tuple, width=pen_px, joint="round")

        buf = io.BytesIO()
        img.save(buf, format="PNG", dpi=(dpi, dpi))
        buf.seek(0)
        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="plotter_export_{dpi}dpi.png"'}
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class GenerateGCodeRequest(BaseModel):
    strokes: RenderedStrokes
    machine: MachineSettings

@router.post("/pipeline/generate-gcode", response_model=GCodeOutput)
def generate_gcode(
    request: GenerateGCodeRequest,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        return manager.gcode_service.validate_and_generate(request.strokes, request.machine)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class SimulateRequest(BaseModel):
    gcode: str
    pen_up_z: float = 5.0
    rapid_feed_z: float = 600.0
    rapid_feed_xy: float = 3500.0

@router.post("/pipeline/simulate", response_model=SimulationResult)
def simulate_toolpath(
    request: SimulateRequest,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        return manager.simulator.simulate(
            request.gcode,
            default_pen_up_z=request.pen_up_z,
            rapid_feed_z=request.rapid_feed_z,
            rapid_feed_xy=request.rapid_feed_xy,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class DocumentToPlotterRequest(BaseModel):
    document_id: Optional[str] = None
    intermediate_document: Optional[IntermediateDocument] = None
    page_number: int = 1
    options: Optional[DocumentToPlotterOptions] = None

@router.post("/pipeline/document-to-plotter", response_model=DocumentToPlotterResponse)
def convert_document_to_plotter(
    request: DocumentToPlotterRequest,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        converter = DocumentToPlotterConverter()
        int_doc = request.intermediate_document

        if int_doc is None:
            if not request.document_id:
                raise HTTPException(
                    status_code=400,
                    detail="Either document_id or intermediate_document must be provided.",
                )
            doc_engine = _SHARED_DOC_ENGINE
            try:
                int_doc = doc_engine.store.get_intermediate(request.document_id)
                if not int_doc:
                    int_doc = doc_engine.extract(request.document_id)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

        opts = request.options or DocumentToPlotterOptions()
        opts.page_number = request.page_number
        if opts.machine is None or opts.machine.work_area_x_max <= 0:
            opts.machine = manager.machine_settings

        return converter.convert_document(int_doc, opts)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# --- End-to-End Orchestrated Pipeline ---

@router.post("/pipeline/end-to-end", response_model=FullPipelineResponse)
def execute_end_to_end(
    request: FullPipelineRequest,
    manager: PipelineManager = Depends(get_manager),
):
    try:
        return manager.run_full_pipeline(request)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# --- CNC Machine Configuration & FluidNC Endpoints ---

class CNCConfigResponse(BaseModel):
    machine: MachineSettings
    fluidnc: FluidNCSettings

@router.get("/cnc/config", response_model=CNCConfigResponse)
def get_cnc_config(manager: PipelineManager = Depends(get_manager)):
    return CNCConfigResponse(
        machine=manager.machine_settings,
        fluidnc=manager.fluidnc_settings,
    )

@router.put("/cnc/config", response_model=CNCConfigResponse)
def update_cnc_config(
    machine: MachineSettings,
    fluidnc: FluidNCSettings,
    manager: PipelineManager = Depends(get_manager),
):
    manager.save_machine_settings(machine)
    manager.update_fluidnc_settings(fluidnc)
    return CNCConfigResponse(machine=machine, fluidnc=fluidnc)

@router.get("/cnc/status", response_model=FluidNCStatus)
async def get_fluidnc_status(manager: PipelineManager = Depends(get_manager)):
    return await manager.fluidnc_client.get_status()

class CommandRequest(BaseModel):
    command: str

@router.post("/cnc/command")
async def send_cnc_command(
    request: CommandRequest,
    manager: PipelineManager = Depends(get_manager),
):
    res = await manager.fluidnc_client.send_command(request.command)
    return res

class StreamJobRequest(BaseModel):
    gcode: str

@router.post("/cnc/stream-job")
async def stream_gcode_job(
    request: StreamJobRequest,
    manager: PipelineManager = Depends(get_manager),
):
    # Strip RS-274NGC (...) and ;... comments so only pure executable commands reach FluidNC
    lines = []
    for raw_line in request.gcode.splitlines():
        clean = re.sub(r"\([^)]*\)", "", raw_line).split(";")[0].strip()
        if clean:
            lines.append(clean)
    if not lines:
        raise HTTPException(status_code=400, detail="No executable G-code lines found in request.")
    return await manager.fluidnc_client.stream_gcode_lines(lines)
