import sys
sys.path.insert(0, 'backend')

from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
from app.document_processor.intermediate_store import IntermediateStore
from app.models.schemas import MachineSettings, PageLayoutConfig

store = IntermediateStore()
doc = store.get_intermediate("DOC_C937DD4113")
assert doc is not None, "Document DOC_C937DD4113 not found"

converter = DocumentToPlotterConverter()
opts = DocumentToPlotterOptions(
    page_number=1,
    auto_fit_bed=True,
    target_layout=PageLayoutConfig(page_width_mm=210.0, page_height_mm=297.0, margin_left_mm=15.0, margin_right_mm=15.0, margin_top_mm=15.0, margin_bottom_mm=15.0)
)

page = doc.pages[0]
res = converter.convert_page(page, doc_id="DOC_C937DD4113", filename=doc.filename, source_type=doc.source_type, total_pages=len(doc.pages), options=opts)
bounds = res.rendered.bounds
print("Current bounds with A4 target layout:")
print(f"  X: [{bounds.x_min:.2f}, {bounds.x_max:.2f}] mm (Page width: 210 mm, right margin: 195 mm)")
print(f"  Y: [{bounds.y_min:.2f}, {bounds.y_max:.2f}] mm (Page height: 297 mm, bottom margin: 282 mm)")
if bounds.x_max > 210.0:
    print(f"  ALERT: x_max ({bounds.x_max:.2f} mm) EXCEEDS page width 210 mm by {bounds.x_max - 210.0:.2f} mm! CLIPPED!")
elif bounds.x_max > 195.0:
    print(f"  WARNING: x_max ({bounds.x_max:.2f} mm) exceeds right margin 195 mm!")
