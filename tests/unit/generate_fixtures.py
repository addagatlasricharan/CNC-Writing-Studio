import os
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_COLOR_INDEX
import fitz
import numpy as np
import cv2

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

def create_txt_fixture():
    content = """CNC Handwriting Studio Specification

1. PROJECT OVERVIEW
This is the core specification for the high-precision CNC handwriting engine.
Physical paper dimensions, margins, and toolpath limits are strictly enforced.

1.1 Supported Inputs
The document engine accepts multiple digital source formats.
Each format is parsed into the Intermediate Document Representation.

1.1.1 Format Details
* Multi-page PDF extraction with PyMuPDF
- Microsoft Word DOCX run-level formatting
• Plain text and pasted note processing
* High-resolution PNG and JPG image OCR

2. EXECUTION WORKFLOW
Following ingestion, the system executes three sequential steps:
1. Parse raw structure and extract bounding boxes.
2. Review and correct text regions via the OCR interface.
3. Generate smooth single-stroke vector paths.

Supported currency and symbols: ₹ 500, € 100, £ 50, © 2026, Studio™, ® Registered, ±0.05mm, ≤ 10ms, ≥ 95%, A → B, ✓ Verified.
"""
    with open(FIXTURES_DIR / "sample.txt", "w", encoding="utf-8") as f:
        f.write(content)
    print("Created sample.txt")

def create_docx_fixture():
    doc = docx.Document()
    doc.add_heading("CNC Handwriting Studio Architecture", level=1)
    
    p1 = doc.add_paragraph("This document validates Word extraction with ")
    
    r_bold = p1.add_run("bold text, ")
    r_bold.bold = True
    r_bold.font.name = "Calibri"
    r_bold.font.size = Pt(11)
    
    r_italic = p1.add_run("italicized terms, ")
    r_italic.italic = True
    r_italic.font.color.rgb = RGBColor(0, 102, 204)  # #0066CC
    
    r_under = p1.add_run("underlined specifications, ")
    r_under.underline = True
    
    r_highlight = p1.add_run("highlighted notices, ")
    r_highlight.font.highlight_color = WD_COLOR_INDEX.YELLOW
    
    r_super = p1.add_run("superscript² ")
    r_super.font.superscript = True
    
    r_sub = p1.add_run("and subscript₀.")
    r_sub.font.subscript = True

    doc.add_heading("Hardware Specifications", level=2)
    doc.add_paragraph("CoreXY Gantry with NEMA 17 Steppers", style="List Bullet")
    doc.add_paragraph("FluidNC ESP32 Controller on 2.4GHz Wi-Fi", style="List Bullet")
    doc.add_paragraph("RC Micro-Servo Pen Plunge Mechanism", style="List Bullet")

    doc.add_heading("Commissioning Steps", level=3)
    doc.add_paragraph("1. Power on the 24V linear power supply.", style="List Number")
    doc.add_paragraph("2. Connect to the FluidNC Wi-Fi access point.", style="List Number")
    doc.add_paragraph("3. Execute homing cycle $H.", style="List Number")

    # Table
    table = doc.add_table(rows=1, cols=3)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Axis"
    hdr_cells[1].text = "Travel (mm)"
    hdr_cells[2].text = "Max Speed (mm/min)"

    row_data = [
        ("X Axis", "300.0", "4000"),
        ("Y Axis", "220.0", "4000"),
        ("Z Pen", "10.0", "800"),
    ]
    for axis, travel, speed in row_data:
        row_cells = table.add_row().cells
        row_cells[0].text = axis
        row_cells[1].text = travel
        row_cells[2].text = speed

    doc.save(str(FIXTURES_DIR / "sample.docx"))
    print("Created sample.docx")

def create_pdf_fixture():
    doc = fitz.open()
    page = doc.new_page(width=595.32, height=841.92)  # A4

    arial_path = "C:/Windows/Fonts/arial.ttf"
    has_arial = os.path.exists(arial_path)
    font_name = "F_ARIAL" if has_arial else "helv"
    if has_arial:
        page.insert_font(fontname="F_ARIAL", fontfile=arial_path)

    # Title
    page.insert_text((50, 70), "CNC Handwriting Studio Blueprint", fontsize=18, fontname="helv", color=(0.1, 0.2, 0.4))
    
    # Heading
    page.insert_text((50, 110), "1. Abstract & Scope", fontsize=14, fontname="helv", color=(0.2, 0.3, 0.5))
    
    # Body text with Unicode
    body = (
        "This sample PDF validates PyMuPDF structural extraction including bounding boxes, "
        "reading order preservation, and table identification. Currency symbols: ₹ 500, € 100, "
        "and mathematical notations: ±0.02, ≤ 10, ≥ 90, A → B, Verified."
    )
    page.insert_textbox(fitz.Rect(50, 125, 545, 180), body, fontsize=10, fontname=font_name)

    # Bullet list block
    bullet_text = (
        "• High precision vector stroke generation\n"
        "• FluidNC G-code streaming via Wi-Fi\n"
        "• Micro-servo pen lift actuation"
    )
    page.insert_textbox(fitz.Rect(50, 190, 545, 240), bullet_text, fontsize=10, fontname=font_name)

    # Table with borders
    page.draw_rect(fitz.Rect(50, 260, 500, 340), color=(0.7, 0.7, 0.7), width=1)
    page.draw_line(fitz.Point(50, 285), fitz.Point(500, 285), color=(0.7, 0.7, 0.7), width=1)
    page.draw_line(fitz.Point(200, 260), fitz.Point(200, 340), color=(0.7, 0.7, 0.7), width=1)
    page.draw_line(fitz.Point(350, 260), fitz.Point(350, 340), color=(0.7, 0.7, 0.7), width=1)

    page.insert_text((60, 278), "Module", fontsize=10, fontname="helv")
    page.insert_text((210, 278), "Status", fontsize=10, fontname="helv")
    page.insert_text((360, 278), "Verification", fontsize=10, fontname="helv")

    page.insert_text((60, 310), "Document Parser", fontsize=9, fontname="helv")
    page.insert_text((210, 310), "Active", fontsize=9, fontname="helv")
    page.insert_text((360, 310), "Unit Tested", fontsize=9, fontname="helv")

    doc.save(str(FIXTURES_DIR / "sample.pdf"))
    doc.close()
    print("Created sample.pdf")

def create_multi_page_table_fixture():
    doc = fitz.open()
    
    # Page 1: Table near bottom
    p1 = doc.new_page(width=595.32, height=841.92)
    p1.insert_text((50, 60), "Multi-Page Table Test - Part 1", fontsize=16, fontname="helv")
    # Draw table near bottom (y0 = 600, y1 = 800)
    p1.draw_rect(fitz.Rect(50, 600, 500, 800), color=(0.6, 0.6, 0.6), width=1)
    p1.draw_line(fitz.Point(50, 630), fitz.Point(500, 630), color=(0.6, 0.6, 0.6), width=1)
    p1.draw_line(fitz.Point(250, 600), fitz.Point(250, 800), color=(0.6, 0.6, 0.6), width=1)
    p1.insert_text((60, 620), "Component", fontsize=10, fontname="helv")
    p1.insert_text((260, 620), "Specification", fontsize=10, fontname="helv")
    p1.insert_text((60, 660), "Stepper X", fontsize=9, fontname="helv")
    p1.insert_text((260, 660), "NEMA 17 42mm", fontsize=9, fontname="helv")

    # Page 2: Continuation near top (y0 = 60, y1 = 250)
    p2 = doc.new_page(width=595.32, height=841.92)
    p2.draw_rect(fitz.Rect(50, 60, 500, 250), color=(0.6, 0.6, 0.6), width=1)
    p2.draw_line(fitz.Point(50, 90), fitz.Point(500, 90), color=(0.6, 0.6, 0.6), width=1)
    p2.draw_line(fitz.Point(250, 60), fitz.Point(250, 250), color=(0.6, 0.6, 0.6), width=1)
    p2.insert_text((60, 80), "Component", fontsize=10, fontname="helv")
    p2.insert_text((260, 80), "Specification", fontsize=10, fontname="helv")
    p2.insert_text((60, 120), "Stepper Y", fontsize=9, fontname="helv")
    p2.insert_text((260, 120), "NEMA 17 48mm", fontsize=9, fontname="helv")

    doc.save(str(FIXTURES_DIR / "multi_page_table.pdf"))
    doc.close()
    print("Created multi_page_table.pdf")

def create_multi_column_fixture():
    doc = fitz.open()
    page = doc.new_page(width=595.32, height=841.92)

    # Full-width header
    page.insert_text((50, 50), "Two-Column Newsletter Blueprint", fontsize=16, fontname="helv")

    # Column 1 (Left: x in 50..270)
    col1_text = (
        "Left Column Block 1: The Left Column should be read completely before "
        "the reader proceeds to the Right Column. It details the mechanical gantry."
    )
    page.insert_textbox(fitz.Rect(50, 80, 270, 160), col1_text, fontsize=10, fontname="helv")

    col1_text2 = (
        "Left Column Block 2: Additional details for the Left Column gantry bearings "
        "and belt tensioners."
    )
    page.insert_textbox(fitz.Rect(50, 180, 270, 260), col1_text2, fontsize=10, fontname="helv")

    # Column 2 (Right: x in 320..540)
    col2_text = (
        "Right Column Block 1: The Right Column contains electronic motor drivers "
        "and microstepping configurations."
    )
    page.insert_textbox(fitz.Rect(320, 80, 540, 160), col2_text, fontsize=10, fontname="helv")

    col2_text2 = (
        "Right Column Block 2: Microcontroller pinouts and ESP32 GPIO allocations."
    )
    page.insert_textbox(fitz.Rect(320, 180, 540, 260), col2_text2, fontsize=10, fontname="helv")

    doc.save(str(FIXTURES_DIR / "multi_column.pdf"))
    doc.close()
    print("Created multi_column.pdf")

def create_scanned_pdf_fixture():
    doc = fitz.open()
    page = doc.new_page(width=595.32, height=841.92)

    # Insert a bitmap image containing printed text with NO digital text layer
    img = np.ones((600, 800, 3), dtype=np.uint8) * 255
    cv2.putText(img, "SCANNED PAGE OCR TEST", (80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.putText(img, "This page contains only bitmap image pixels.", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2)
    cv2.putText(img, "PyMuPDF text extraction will be empty.", (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2)
    cv2.putText(img, "RapidOCR must detect and extract these lines.", (80, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2)

    _, img_encoded = cv2.imencode(".png", img)
    page.insert_image(fitz.Rect(50, 50, 545, 420), stream=img_encoded.tobytes())

    doc.save(str(FIXTURES_DIR / "scanned_page.pdf"))
    doc.close()
    print("Created scanned_page.pdf")

def create_image_fixtures():
    # 1. Mixed image (diagram + text lines)
    img_mixed = np.ones((500, 700, 3), dtype=np.uint8) * 255
    cv2.rectangle(img_mixed, (50, 50), (250, 220), (50, 50, 180), 3)
    cv2.circle(img_mixed, (150, 135), 45, (180, 50, 50), 2)
    cv2.line(img_mixed, (50, 50), (250, 220), (80, 120, 80), 2)
    cv2.putText(img_mixed, "Gantry Schematic (Diagram)", (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1)

    cv2.putText(img_mixed, "DOCUMENT SCAN SAMPLE", (320, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(img_mixed, "High-resolution OCR input", (320, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1)
    cv2.putText(img_mixed, "Preserve diagrams as graphics", (320, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1)
    cv2.putText(img_mixed, "Extract text lines accurately", (320, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1)

    cv2.imwrite(str(FIXTURES_DIR / "sample_scanned.png"), img_mixed)
    print("Created sample_scanned.png")

    # 2. Text-only image (no diagrams)
    img_text = np.ones((400, 600, 3), dtype=np.uint8) * 255
    cv2.putText(img_text, "CLEAN PRINTED DOCUMENT", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    cv2.putText(img_text, "Line 1: Standard single stroke font.", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1)
    cv2.putText(img_text, "Line 2: High accuracy character extraction.", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1)
    cv2.putText(img_text, "Line 3: Zero diagram elements expected.", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1)

    cv2.imwrite(str(FIXTURES_DIR / "sample_text_only.png"), img_text)
    print("Created sample_text_only.png")

    # 3. Diagram-only image (no text)
    img_diagram = np.ones((400, 500, 3), dtype=np.uint8) * 255
    cv2.rectangle(img_diagram, (60, 60), (440, 340), (20, 20, 180), 4)
    cv2.circle(img_diagram, (250, 200), 80, (180, 20, 20), 3)
    cv2.line(img_diagram, (60, 60), (440, 340), (40, 160, 40), 2)
    cv2.line(img_diagram, (60, 340), (440, 60), (40, 160, 40), 2)

    cv2.imwrite(str(FIXTURES_DIR / "sample_diagram_only.png"), img_diagram)
    print("Created sample_diagram_only.png")

if __name__ == "__main__":
    create_txt_fixture()
    create_docx_fixture()
    create_pdf_fixture()
    create_multi_page_table_fixture()
    create_multi_column_fixture()
    create_scanned_pdf_fixture()
    create_image_fixtures()
