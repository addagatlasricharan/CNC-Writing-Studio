import os
import sys
import io
import fitz
from pathlib import Path

sys.path.insert(0, os.path.abspath('backend'))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from app.document_processor.pdf_parser import PdfParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.models.schemas import MachineSettings

pdf_path = r'C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274472_1009a9bd.pdf'
out_dir = Path('backend/data_output/pdf1_evaluation')
out_dir.mkdir(parents=True, exist_ok=True)

print("--- 1. Parsing PDF 1 with updated PdfParser ---")
parser = PdfParser()
pages = parser.parse(pdf_path, out_dir)
print(f"Parsed {len(pages)} pages successfully.")

print("--- 2. Converting pages with DocumentToPlotterConverter ---")
plotter_service = DocumentToPlotterConverter()
machine = MachineSettings(work_area_width_mm=210.0, work_area_height_mm=297.0)

for p_idx, page in enumerate(pages):
    page_num = p_idx + 1
    opts = DocumentToPlotterOptions(
        page_number=page_num,
        machine=machine,
    )
    res = plotter_service.convert_page(
        page=page,
        doc_id="PDF1_TEST",
        filename=f"media_1793545274472_1009a9bd.pdf",
        source_type="pdf",
        total_pages=len(pages),
        options=opts,
    )
    svg_path = out_dir / f"page_{page_num}.svg"
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(res.svg.svg_content)
        
    # Render SVG to PNG using PyMuPDF
    svg_doc = fitz.open(stream=res.svg.svg_content.encode("utf-8"), filetype="svg")
    svg_page = svg_doc[0]
    pix = svg_page.get_pixmap(dpi=150)
    png_path = out_dir / f"page_{page_num}.png"
    pix.save(str(png_path))
    print(f"Page {page_num}: strokes={res.rendered.stroke_count}, points={res.rendered.point_count} -> saved {png_path.name}")

print("--- 3. Conversion finished ---")
