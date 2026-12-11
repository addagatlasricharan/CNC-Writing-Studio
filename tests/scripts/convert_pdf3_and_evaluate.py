import sys
import io
from pathlib import Path
import fitz

from app.document_processor.pdf_parser import PdfParser
from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.models.schemas import MachineSettings

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

pdf_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274613_e1773b80.pdf")
out_dir = Path("backend/data_output/pdf3_evaluation")
out_dir.mkdir(parents=True, exist_ok=True)

print("--- 1. Parsing PDF 3 with PdfParser ---")
parser = PdfParser()
pages = parser.parse(pdf_path, assets_dir=out_dir)
print(f"Parsed {len(pages)} pages successfully.")

print("--- 2. Converting pages with DocumentToPlotterConverter ---")
machine = MachineSettings(work_area_x=297.0, work_area_y=210.0, bed_margin=5.0)
options = DocumentToPlotterOptions(
    machine=machine,
    paper_size="letter",
    suppress_duplicates=True,
    image_vector_mode="centerline",
    diagram_vector_mode="centerline",
)
converter = DocumentToPlotterConverter()

for p_idx, page in enumerate(pages):
    conv_res = converter.convert_page(page, options=options, doc_id="pdf3")
    raw_svg = conv_res.svg.svg if hasattr(conv_res.svg, "svg") else str(conv_res.svg)
    svg_path = out_dir / f"page_{p_idx+1}.svg"
    svg_path.write_text(raw_svg, encoding="utf-8")
    
    # Rasterize SVG to PNG using fitz
    svg_doc = fitz.open(stream=raw_svg.encode("utf-8"), filetype="svg")
    svg_page = svg_doc[0]
    pix = svg_page.get_pixmap(dpi=150)
    png_path = out_dir / f"page_{p_idx+1}.png"
    pix.save(str(png_path))
    
    total_strokes = len(conv_res.rendered.strokes)
    total_points = sum(len(s) for s in conv_res.rendered.strokes)
    print(f"Page {p_idx+1:2d}: elements={len(page.elements)}, strokes={total_strokes}, points={total_points} -> saved page_{p_idx+1}.png")

print("--- 3. Conversion finished for PDF 3 ---")

