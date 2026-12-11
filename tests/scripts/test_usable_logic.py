import sys
sys.path.insert(0, 'backend')

from app.models.schemas import MachineSettings, PageLayoutConfig

def calc_usable(opts_target_layout, bed_w, bed_h, margin_l, margin_r, margin_t, margin_b):
    if opts_target_layout:
        target_w = min(opts_target_layout.page_width_mm, bed_w)
        target_h = min(opts_target_layout.page_height_mm, bed_h)
    else:
        target_w = bed_w
        target_h = bed_h
    usable_w = max(10.0, target_w - margin_l - margin_r)
    usable_h = max(10.0, target_h - margin_t - margin_b)
    return usable_w, usable_h

# Case 1: No target layout specified (default bed layout)
u_w, u_h = calc_usable(None, 300.0, 220.0, 15.0, 15.0, 15.0, 15.0)
print(f"Case 1 (Bed): usable_w = {u_w}, usable_h = {u_h}")
assert u_w == 270.0

# Case 2: A4 target layout specified
a4 = PageLayoutConfig(page_width_mm=210.0, page_height_mm=297.0, margin_left_mm=15.0, margin_right_mm=15.0, margin_top_mm=15.0, margin_bottom_mm=15.0)
u_w2, u_h2 = calc_usable(a4, 300.0, 220.0, 15.0, 15.0, 15.0, 15.0)
print(f"Case 2 (A4 on Bed): usable_w = {u_w2}, usable_h = {u_h2}")
assert u_w2 == 180.0
assert u_h2 == 190.0
print("Both cases verified perfectly!")

