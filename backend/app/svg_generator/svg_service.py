import re
from typing import List, Tuple
from xml.sax.saxutils import escape as xml_escape

from app.models.schemas import (
    RenderedStrokes,
    SVGGenerationOptions,
    SVGOutput,
)

_SAFE_COLOR_RE = re.compile(r"^(?:#[0-9a-fA-F]{3,8}|[a-zA-Z]{3,20})$")


def _safe_svg_color(color: str, fallback: str = "#1a365d") -> str:
    candidate = (color or "").strip()
    if _SAFE_COLOR_RE.fullmatch(candidate):
        return xml_escape(candidate, {'"': "&quot;", "'": "&apos;"})
    return fallback

class SVGService:
    """
    Generates millimeter-accurate, production-quality SVG vector representations
    from rendered single-stroke polylines, with structured layer groups.
    """

    def __init__(self):
        pass

    def generate(self, strokes_data: RenderedStrokes, options: SVGGenerationOptions) -> SVGOutput:
        layout = strokes_data.layout
        width = layout.page_width_mm
        height = layout.page_height_mm
        dpi = getattr(options, "raster_dpi", 600)
        px_w = int(round(width * (dpi / 25.4)))
        px_h = int(round(height * (dpi / 25.4)))

        svg_parts: List[str] = []
        svg_parts.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width}mm" height="{height}mm" '
            f'viewBox="0 0 {width} {height}" '
            f'style="background-color: #ffffff;">'
        )
        svg_parts.append(
            f'  <!-- CNC Handwriting Studio Professional SVG | Physical: {width:.1f}x{height:.1f} mm | Near-4K Target: {px_w}x{px_h} px @ {dpi} DPI -->'
        )

        # 1. Page Boundary Layer
        if options.show_page_bounds:
            svg_parts.append(
                f'  <g id="page-boundary">\n'
                f'    <rect x="0" y="0" width="{width}" height="{height}" '
                f'fill="#ffffff" stroke="#cbd5e0" stroke-width="0.5" />\n'
                f'  </g>'
            )

        # 2. Margins Layer
        if options.show_margins:
            margin_w = width - layout.margin_left_mm - layout.margin_right_mm
            margin_h = height - layout.margin_top_mm - layout.margin_bottom_mm
            svg_parts.append(
                f'  <g id="margin-guidelines">\n'
                f'    <rect x="{layout.margin_left_mm}" y="{layout.margin_top_mm}" '
                f'width="{margin_w}" height="{margin_h}" '
                f'fill="none" stroke="#e2e8f0" stroke-width="0.3" stroke-dasharray="2,2" />\n'
                f'  </g>'
            )

        # 3. Rapid Air Travel moves (Diagnostic)
        if options.show_rapid_travel and len(strokes_data.strokes) > 1:
            rapid_lines: List[str] = []
            for i in range(len(strokes_data.strokes) - 1):
                end_curr = strokes_data.strokes[i][-1]
                start_next = strokes_data.strokes[i + 1][0]
                rapid_lines.append(
                    f'    <line x1="{end_curr[0]}" y1="{end_curr[1]}" '
                    f'x2="{start_next[0]}" y2="{start_next[1]}" />'
                )
            if rapid_lines:
                svg_parts.append(
                    f'  <g id="rapid-travel" stroke="#f56565" stroke-width="0.15" stroke-dasharray="1,1" opacity="0.6">\n'
                    + "\n".join(rapid_lines)
                    + "\n  </g>"
                )

        # 4. Handwriting Strokes Layer
        safe_color = _safe_svg_color(options.stroke_color)
        svg_parts.append(
            f'  <g id="handwriting-strokes" fill="none" '
            f'stroke="{safe_color}" stroke-width="{float(options.stroke_width_mm)}" '
            f'stroke-linecap="round" stroke-linejoin="round">'
        )

        for stroke in strokes_data.strokes:
            if not stroke:
                continue
            if len(stroke) == 1:
                # Dot / single point: represented as a tiny circle or micro-line
                pt = stroke[0]
                svg_parts.append(
                    f'    <circle cx="{pt[0]}" cy="{pt[1]}" r="{float(options.stroke_width_mm) / 2.0}" fill="{safe_color}" />'
                )
            else:
                pts_str = " ".join(f"{p[0]},{p[1]}" for p in stroke)
                svg_parts.append(f'    <polyline points="{pts_str}" />')

        svg_parts.append("  </g>")
        svg_parts.append("</svg>")

        svg_content = "\n".join(svg_parts)

        return SVGOutput(
            svg_content=svg_content,
            width_mm=width,
            height_mm=height,
            stroke_count=len(strokes_data.strokes),
            bounds=strokes_data.bounds,
        )
