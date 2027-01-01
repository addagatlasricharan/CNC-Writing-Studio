import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from app.core.config import STORAGE_DIR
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
from app.document_processor.processor import DocumentProcessor
from app.renderer.stroke_engine import StrokeEngine
from app.svg_generator.svg_service import SVGService
from app.gcode_generator.gcode_service import GCodeService
from app.simulator.toolpath_simulator import ToolpathSimulator
from app.cnc.fluidnc_client import FluidNCClient

logger = logging.getLogger(__name__)

class PipelineManager:
    """
    Central orchestration service managing the end-to-end transformation pipeline,
    machine profiles, and CNC execution controllers.
    """

    def __init__(self):
        self.doc_processor = DocumentProcessor()
        self.stroke_engine = StrokeEngine()
        self.svg_service = SVGService()
        self.gcode_service = GCodeService()
        self.simulator = ToolpathSimulator()

        self.machine_settings = MachineSettings()
        self.fluidnc_settings = FluidNCSettings()
        self.fluidnc_client = FluidNCClient(self.fluidnc_settings)

        self.profiles_file = STORAGE_DIR / "machine_profiles.json"
        self._load_profiles()

    def _load_profiles(self):
        if self.profiles_file.exists():
            try:
                with open(self.profiles_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and ("machine" in data or "fluidnc" in data):
                    if data.get("machine"):
                        self.machine_settings = MachineSettings(**data["machine"])
                    if data.get("fluidnc"):
                        self.fluidnc_settings = FluidNCSettings(**data["fluidnc"])
                        self.fluidnc_client = FluidNCClient(self.fluidnc_settings)
                else:
                    # Legacy flat machine-settings schema compatibility
                    self.machine_settings = MachineSettings(**data)
            except Exception as e:
                logger.warning(f"Failed to load machine profile: {e}")

    def _persist_profiles(self):
        payload = {
            "machine": self.machine_settings.model_dump(),
            "fluidnc": self.fluidnc_settings.model_dump(),
        }
        with open(self.profiles_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def save_machine_settings(self, settings: MachineSettings):
        self.machine_settings = settings
        self._persist_profiles()

    def update_fluidnc_settings(self, settings: FluidNCSettings):
        self.fluidnc_settings = settings
        self.fluidnc_client = FluidNCClient(settings)
        self._persist_profiles()

    def run_full_pipeline(self, request: FullPipelineRequest) -> FullPipelineResponse:
        # Stage 1: Document Processing (match selected font metrics, spacing & alignment)
        extracted = self.doc_processor.process(
            request.document,
            font_size_mm=request.rendering.style.font_size_mm,
            line_spacing_mm=request.rendering.style.line_spacing_mm,
            font_family=request.rendering.style.font_family,
            letter_spacing_mm=request.rendering.style.letter_spacing_mm,
            word_spacing_mm=request.rendering.style.word_spacing_mm,
            text_align=request.rendering.style.text_align,
        )

        # Stage 2: Stroke Rendering with Humanization
        rendered = self.stroke_engine.render(extracted, request.rendering)

        # Stage 3: SVG Generation
        svg_out = self.svg_service.generate(rendered, request.svg)

        # Stage 4: G-code Generation & Safety Validation
        gcode_out = self.gcode_service.validate_and_generate(rendered, request.machine)

        # Stage 5: Kinematic Simulation
        sim_result = self.simulator.simulate(
            gcode_out.gcode,
            default_pen_up_z=request.machine.pen_up_z,
            rapid_feed_z=request.machine.feed_rate_z_rapid,
            rapid_feed_xy=request.machine.feed_rate_travel,
        )

        return FullPipelineResponse(
            extracted=extracted,
            rendered=rendered,
            svg=svg_out,
            gcode=gcode_out,
            simulation=sim_result,
        )
