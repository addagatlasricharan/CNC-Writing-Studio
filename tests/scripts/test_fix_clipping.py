import sys
sys.path.insert(0, 'backend')

from app.document_processor.intermediate_store import IntermediateStore
from app.models.schemas import MachineSettings, PageLayoutConfig

store = IntermediateStore()
doc = store.get_intermediate("DOC_C937DD4113")
page = doc.pages[0]

src_w = page.width_mm
src_h = page.height_mm
bed_w = 300.0
bed_h = 220.0
page_w = 210.0
page_h = 297.0
margin_l = 15.0
margin_r = 15.0
margin_t = 15.0
margin_b = 15.0

# Usable boundary MUST be bounded by page dimensions as well as bed dimensions
usable_w = max(10.0, min(page_w, bed_w) - margin_l - margin_r)
usable_h = max(10.0, min(page_h, bed_h) - margin_t - margin_b)

scale_x = usable_w / src_w
scale_y = usable_h / src_h
if src_w <= usable_w and src_h <= usable_h:
    global_scale = 1.0
else:
    global_scale = min(scale_x, scale_y)

offset_x = margin_l + (usable_w - (src_w * global_scale)) / 2.0
offset_y = margin_t + (usable_h - (src_h * global_scale)) / 2.0

print(f"Calculated usable_w: {usable_w} mm, usable_h: {usable_h} mm")
print(f"Global scale: {global_scale:.4f}, offset_x: {offset_x:.2f} mm, offset_y: {offset_y:.2f} mm")
max_x = offset_x + src_w * global_scale
max_y = offset_y + src_h * global_scale
print(f"Max X: {max_x:.2f} mm (Limit: {page_w - margin_r} mm)")
print(f"Max Y: {max_y:.2f} mm (Limit: {min(page_h, bed_h) - margin_b} mm)")
assert max_x <= page_w - margin_r + 0.001
assert max_y <= min(page_h, bed_h) - margin_b + 0.001
print("SUCCESS: Content is guaranteed to stay within margins and fit the page without clipping!")

