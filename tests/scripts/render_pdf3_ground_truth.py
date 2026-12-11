import fitz
from pathlib import Path

pdf_path = Path(r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274613_e1773b80.pdf")
out_dir = Path("backend/data_output/pdf3_evaluation")
out_dir.mkdir(parents=True, exist_ok=True)

doc = fitz.open(pdf_path)
print(f"Rendering {len(doc)} pages of PDF 3 to 150 DPI PNG...")

for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=150)
    png_path = out_dir / f"orig_page_{i+1}.png"
    pix.save(str(png_path))
    print(f"Page {i+1} saved: {png_path.name} ({pix.width}x{pix.height})")

print("Done rendering ground truth for PDF 3.")

