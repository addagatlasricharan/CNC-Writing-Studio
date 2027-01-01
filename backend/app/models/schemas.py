from typing import List, Tuple, Optional, Literal
from pydantic import BaseModel, Field

# --- Document & Layout Models ---

class PageLayoutConfig(BaseModel):
    page_width_mm: float = Field(default=210.0, description="Page width in millimeters (A4 default: 210mm)")
    page_height_mm: float = Field(default=297.0, description="Page height in millimeters (A4 default: 297mm)")
    margin_top_mm: float = Field(default=25.0, ge=0.0)
    margin_bottom_mm: float = Field(default=25.0, ge=0.0)
    margin_left_mm: float = Field(default=25.0, ge=0.0)
    margin_right_mm: float = Field(default=25.0, ge=0.0)

class DocumentInput(BaseModel):
    text: str = Field(..., description="Raw text or formatted document content")
    format: Literal["raw", "markdown"] = Field(default="raw")
    layout: PageLayoutConfig = Field(default_factory=PageLayoutConfig)

class ExtractedLine(BaseModel):
    line_number: int
    text: str
    y_position_mm: float
    x_start_mm: float
    x_end_mm: float

class ExtractedContent(BaseModel):
    lines: List[ExtractedLine]
    total_lines: int
    word_count: int
    layout: PageLayoutConfig

# --- Rendering & Stroke Models ---

class StrokeStyle(BaseModel):
    font_family: Literal[
        "hershey_simplex",
        "hershey_script",
        "hershey_serif",
        "mq_pro_15",
        "mq_pro_18",
        "mq_pro_19",
        "mq_pro_20_ultra",
        "mq_pro_30_ultra",
        "mq_pro_38",
        "mq_pro_40",
        "mq_pro_41",
    ] = Field(
        default="hershey_simplex", description="Single-stroke vector font family"
    )
    font_size_mm: float = Field(default=4.5, gt=0.5, le=30.0, description="Cap height in millimeters")
    line_spacing_mm: float = Field(default=8.0, gt=1.0, description="Vertical distance between baseline rows")
    letter_spacing_mm: float = Field(default=0.4, ge=0.0)
    word_spacing_mm: float = Field(default=2.5, gt=0.5)
    text_align: Literal["left", "center", "right"] = Field(default="left")

class HumanizeConfig(BaseModel):
    enabled: bool = Field(default=True, description="Enable natural human hand jitter and variations")
    baseline_jitter_mm: float = Field(default=0.15, ge=0.0, le=2.0, description="Natural vertical baseline drift")
    character_slant_deg: float = Field(default=4.0, ge=-25.0, le=25.0, description="Average handwriting slant in degrees")
    slant_jitter_deg: float = Field(default=1.5, ge=0.0, le=10.0, description="Random wobble in slant angle")
    spacing_jitter_mm: float = Field(default=0.1, ge=0.0, le=1.0, description="Random variation in inter-word spacing")
    random_seed: Optional[int] = Field(default=None, description="Seed for deterministic reproduction")

class RenderingOptions(BaseModel):
    layout: PageLayoutConfig = Field(default_factory=PageLayoutConfig)
    style: StrokeStyle = Field(default_factory=StrokeStyle)
    humanize: HumanizeConfig = Field(default_factory=HumanizeConfig)

class BoundingBox(BaseModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float

class RenderedStrokes(BaseModel):
    # Each stroke is an ordered list of [x, y] coordinates in millimeters
    strokes: List[List[Tuple[float, float]]]
    bounds: BoundingBox
    stroke_count: int
    point_count: int
    layout: PageLayoutConfig
    unsupported_glyphs: List[str] = Field(
        default_factory=list,
        description="Characters missing from the selected single-stroke font (substituted or transliterated)",
    )

# --- SVG Generation Models ---

class SVGGenerationOptions(BaseModel):
    stroke_color: str = Field(default="#1a365d")
    stroke_width_mm: float = Field(default=0.4, gt=0.05, le=2.0)
    show_page_bounds: bool = Field(default=True)
    show_margins: bool = Field(default=True)
    show_rapid_travel: bool = Field(default=False)
    raster_dpi: Literal[300, 600, 800] = Field(
        default=600,
        description="DPI for raster preview and export resolution (300, 600 default, 800)",
    )

class SVGOutput(BaseModel):
    svg_content: str
    width_mm: float
    height_mm: float
    stroke_count: int
    bounds: BoundingBox

# --- CNC Machine Settings & G-Code Models ---

PenMechanismType = Literal["z_axis", "servo_pwm"]
OriginCornerType = Literal["bottom_left", "top_left"]

class MachineSettings(BaseModel):
    profile_name: str = Field(default="Standard Drawing Plotter")
    work_area_x_max: float = Field(default=300.0, gt=10.0, description="Maximum X travel in mm")
    work_area_y_max: float = Field(default=220.0, gt=10.0, description="Maximum Y travel in mm")
    feed_rate_draw: float = Field(default=1800.0, gt=100.0, le=12000.0, description="Drawing speed mm/min (G1)")
    feed_rate_travel: float = Field(default=3500.0, gt=100.0, le=20000.0, description="Rapid air speed mm/min (G0)")
    feed_rate_z: float = Field(default=600.0, gt=50.0, le=3000.0, description="Z plunge speed mm/min")
    feed_rate_z_rapid: float = Field(default=600.0, gt=50.0, le=6000.0, description="Z rapid retract speed mm/min (G0 Z)")
    pen_mechanism: PenMechanismType = Field(default="z_axis")
    pen_up_z: float = Field(default=5.0, description="Z coordinate for Pen Up (mm)")
    pen_down_z: float = Field(default=0.0, description="Z coordinate for Pen Down (mm)")
    pen_up_command: str = Field(default="M5", description="Command for Servo Pen Up")
    pen_down_command: str = Field(default="M3 S1000", description="Command for Servo Pen Down")
    pen_delay_ms: int = Field(default=50, ge=0, le=2000, description="Dwell time in milliseconds after pen up/down")
    origin_corner: OriginCornerType = Field(default="top_left", description="Paper origin coordinate reference")
    optimize_travel: bool = Field(default=True, description="Apply Nearest Neighbor TSP stroke reordering to minimize air travel")
    enable_arcs: bool = Field(default=False, description="Convert circular stroke segments to G2/G3 biarcs when tolerance <= 0.002mm")
    arc_tolerance_mm: float = Field(default=0.002, ge=0.0001, le=0.01, description="Strict radius difference tolerance for circular arc fitting")
    auto_clamp_bed: bool = Field(default=False, description="Clamp stroke coordinates to safe machine bed limits [0, work_area]")
    safe_park_x: float = Field(default=0.0, ge=0.0)
    safe_park_y: float = Field(default=0.0, ge=0.0)

class GCodeValidationResult(BaseModel):
    is_valid: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    bounds: BoundingBox
    total_draw_distance_mm: float
    total_rapid_distance_mm: float
    total_z_distance_mm: float = Field(default=0.0, description="Total vertical Z-axis travel in mm")
    estimated_draw_time_seconds: float
    pen_lift_count: int

class GCodeOutput(BaseModel):
    gcode: str
    validation: GCodeValidationResult
    filename: str

# --- Simulation Models ---

class ToolpathSegment(BaseModel):
    type: Literal["RAPID", "DRAW", "PEN_UP", "PEN_DOWN"]
    start_point: Tuple[float, float, float]
    end_point: Tuple[float, float, float]
    feed_rate: float

class SimulationResult(BaseModel):
    is_valid: bool
    segments: List[ToolpathSegment]
    bounds: BoundingBox
    total_time_seconds: float
    total_draw_distance_mm: float
    total_rapid_distance_mm: float
    total_z_distance_mm: float = Field(default=0.0, description="Total vertical Z-axis travel in mm")
    stroke_count: int

# --- FluidNC Models ---

class FluidNCSettings(BaseModel):
    ip_address: str = Field(default="192.168.1.100", description="FluidNC ESP32 IP address")
    port: int = Field(default=80, ge=1, le=65535)
    connection_type: Literal["http", "telnet"] = Field(default="http")
    use_mock: bool = Field(default=True, description="Use built-in mock controller for offline development and safety")

class FluidNCStatus(BaseModel):
    connected: bool
    state: Literal["Idle", "Run", "Hold", "Alarm", "Home", "Jog", "Door", "Check", "Sleep", "Offline"]
    mpos: Tuple[float, float, float]
    wpos: Tuple[float, float, float]
    feed_rate: float
    is_mock: bool
    message: str

# --- Full Pipeline Orchestration Models ---

class FullPipelineRequest(BaseModel):
    document: DocumentInput
    rendering: RenderingOptions = Field(default_factory=RenderingOptions)
    svg: SVGGenerationOptions = Field(default_factory=SVGGenerationOptions)
    machine: MachineSettings = Field(default_factory=MachineSettings)

class FullPipelineResponse(BaseModel):
    extracted: ExtractedContent
    rendered: RenderedStrokes
    svg: SVGOutput
    gcode: GCodeOutput
    simulation: SimulationResult
