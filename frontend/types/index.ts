export interface PageLayoutConfig {
  page_width_mm: number;
  page_height_mm: number;
  margin_top_mm: number;
  margin_bottom_mm: number;
  margin_left_mm: number;
  margin_right_mm: number;
}

export interface DocumentInput {
  text: string;
  format: 'raw' | 'markdown';
  layout: PageLayoutConfig;
}

export interface ExtractedLine {
  line_number: number;
  text: string;
  y_position_mm: number;
  x_start_mm: number;
  x_end_mm: number;
}

export interface ExtractedContent {
  lines: ExtractedLine[];
  total_lines: number;
  word_count: number;
  layout: PageLayoutConfig;
}

export interface StrokeStyle {
  font_family: 'hershey_simplex' | 'hershey_script' | 'hershey_serif';
  font_size_mm: number;
  line_spacing_mm: number;
  letter_spacing_mm: number;
  word_spacing_mm: number;
}

export interface HumanizeConfig {
  enabled: boolean;
  baseline_jitter_mm: number;
  character_slant_deg: number;
  slant_jitter_deg: number;
  spacing_jitter_mm: number;
  random_seed?: number | null;
}

export interface RenderingOptions {
  layout: PageLayoutConfig;
  style: StrokeStyle;
  humanize: HumanizeConfig;
}

export interface BoundingBox {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

export interface RenderedStrokes {
  strokes: [number, number][][];
  bounds: BoundingBox;
  stroke_count: number;
  point_count: number;
  layout: PageLayoutConfig;
}

export interface SVGGenerationOptions {
  stroke_color: string;
  stroke_width_mm: number;
  show_page_bounds: boolean;
  show_margins: boolean;
  show_rapid_travel: boolean;
}

export interface SVGOutput {
  svg_content: string;
  width_mm: number;
  height_mm: number;
  stroke_count: number;
  bounds: BoundingBox;
}

export interface MachineSettings {
  profile_name: string;
  work_area_x_max: number;
  work_area_y_max: number;
  feed_rate_draw: number;
  feed_rate_travel: number;
  feed_rate_z: number;
  feed_rate_z_rapid?: number;
  pen_mechanism: 'z_axis' | 'servo_pwm';
  pen_up_z: number;
  pen_down_z: number;
  pen_up_command: string;
  pen_down_command: string;
  pen_delay_ms: number;
  origin_corner: 'bottom_left' | 'top_left';
  optimize_travel: boolean;
  safe_park_x: number;
  safe_park_y: number;
}

export interface GCodeValidationResult {
  is_valid: boolean;
  errors: string[];
  warnings: string[];
  bounds: BoundingBox;
  total_draw_distance_mm: number;
  total_rapid_distance_mm: number;
  total_z_distance_mm?: number;
  estimated_draw_time_seconds: number;
  pen_lift_count: number;
}

export interface GCodeOutput {
  gcode: string;
  validation: GCodeValidationResult;
  filename: string;
}

export interface ToolpathSegment {
  type: 'RAPID' | 'DRAW' | 'PEN_DOWN' | 'PEN_UP';
  start_point: [number, number, number];
  end_point: [number, number, number];
  feed_rate: number;
}

export interface SimulationResult {
  is_valid: boolean;
  segments: ToolpathSegment[];
  bounds: BoundingBox;
  total_time_seconds: number;
  total_draw_distance_mm: number;
  total_rapid_distance_mm: number;
  total_z_distance_mm?: number;
  stroke_count: number;
}

export interface FluidNCSettings {
  ip_address: string;
  port: number;
  connection_type: 'http' | 'telnet';
  use_mock: boolean;
}

export interface FluidNCStatus {
  connected: boolean;
  state: 'Idle' | 'Run' | 'Hold' | 'Alarm' | 'Offline';
  mpos: [number, number, number];
  wpos: [number, number, number];
  feed_rate: number;
  is_mock: boolean;
  message: string;
}

export interface FullPipelineRequest {
  document: DocumentInput;
  rendering: RenderingOptions;
  svg: SVGGenerationOptions;
  machine: MachineSettings;
}

export interface FullPipelineResponse {
  extracted: ExtractedContent;
  rendered: RenderedStrokes;
  svg: SVGOutput;
  gcode: GCodeOutput;
  simulation: SimulationResult;
}
