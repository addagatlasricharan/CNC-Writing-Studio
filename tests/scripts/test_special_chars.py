import sys
sys.path.insert(0, 'backend')
from app.renderer.stroke_engine import StrokeEngine
from app.models.schemas import ExtractedContent, ExtractedLine, RenderingOptions, StrokeStyle, PageLayoutConfig

engine = StrokeEngine()
test_chars = ["•", "✓", "▪", "◆", "➔", "→", "±", "°", "×", "÷", "≤", "≥", "≠"]

layout = PageLayoutConfig(page_width_mm=100, page_height_mm=100)
opts = RenderingOptions(layout=layout, style=StrokeStyle(font_size_mm=3.0, line_spacing_mm=4.0))

baseline_line = ExtractedLine(line_number=1, text="Item test", y_position_mm=20, x_start_mm=10, x_end_mm=30)
base_strokes = len(engine.render(ExtractedContent(lines=[baseline_line], total_lines=1, word_count=2, layout=layout), opts).strokes)
print(f"Base strokes ('Item test'): {base_strokes}")

for ch in test_chars:
    line = ExtractedLine(line_number=1, text=f"Item {ch} test", y_position_mm=20, x_start_mm=10, x_end_mm=35)
    s_count = len(engine.render(ExtractedContent(lines=[line], total_lines=1, word_count=3, layout=layout), opts).strokes)
    diff = s_count - base_strokes
    print(f"Char U+{ord(ch):04X}: total {s_count} (diff: +{diff} strokes)")
