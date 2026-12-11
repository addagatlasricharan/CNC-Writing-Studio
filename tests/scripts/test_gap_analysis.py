import cv2
import numpy as np

img = cv2.imread('backend/tests/fixtures/sample_scanned.png')
# Bbox for DOCUMENT SCAN SAMPLE: [321, 64, 576, 82]
crop = img[64:82, 321:576]
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
_, bin_img = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

# Column projection profile
col_profile = np.sum(bin_img > 0, axis=0)
print("Crop shape:", crop.shape)
print("Col profile length:", len(col_profile))
# Find runs of 0 (blank gaps between ink strokes)
gaps = []
in_gap = False
gap_start = 0
for col_idx, val in enumerate(col_profile):
    if val == 0:
        if not in_gap:
            in_gap = True
            gap_start = col_idx
    else:
        if in_gap:
            in_gap = False
            gaps.append((gap_start, col_idx, col_idx - gap_start))

# Test line 3: Extract text lines accurately
print("\n--- Line 3: Extract text lines accurately ---")
crop3 = img[188:203, 320:514]
gray3 = cv2.cvtColor(crop3, cv2.COLOR_BGR2GRAY)
_, bin_img3 = cv2.threshold(gray3, 200, 255, cv2.THRESH_BINARY_INV)
col_profile3 = np.sum(bin_img3 > 0, axis=0)
gaps3 = []
in_gap = False
gap_start = 0
for col_idx, val in enumerate(col_profile3):
    if val == 0:
        if not in_gap:
            in_gap = True
            gap_start = col_idx
    else:
        if in_gap:
            in_gap = False
            gaps3.append((gap_start, col_idx, col_idx - gap_start))

for g in gaps3:
    if g[2] >= 2:
        print(f"  Col {g[0]}..{g[1]}: width={g[2]}px")
