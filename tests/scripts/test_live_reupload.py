import httpx
import json
import os
import sys

BASE_URL = "http://127.0.0.1:8000"
IMAGE_PATH = r"storage\documents\DOC_05F5842C1F\raw.png"

print(f"Testing live re-upload of {IMAGE_PATH}...")
assert os.path.exists(IMAGE_PATH), f"File {IMAGE_PATH} does not exist"

client = httpx.Client(base_url=BASE_URL, timeout=60.0)

# 1. Upload
with open(IMAGE_PATH, "rb") as f:
    files = {"file": ("gear_mechanism.png", f.read(), "image/png")}
    res = client.post("/api/v1/documents/upload", files=files)

print("Upload response:", res.status_code)
upload_data = res.json()
new_doc_id = upload_data.get("document_id")
print("New Doc ID:", new_doc_id)

# 2. Extract
print(f"\nTriggering extraction for {new_doc_id}...")
res_extract = client.post(f"/api/v1/documents/{new_doc_id}/extract")
print("Extract response:", res_extract.status_code)
extract_data = res_extract.json()
print("Extract summary:", extract_data.get("document_id"), "status:", extract_data.get("status"))

# 3. Document to plotter - Outline mode
print("\nCalling document-to-plotter (diagram_vector_mode='outline')...")
payload_outline = {
    "document_id": new_doc_id,
    "page_number": 1,
    "options": {
        "diagram_vector_mode": "outline",
        "auto_fit_bed": True
    }
}
res_dtp_outline = client.post("/api/pipeline/document-to-plotter", json=payload_outline)
print("DTP Outline response:", res_dtp_outline.status_code)
if res_dtp_outline.status_code != 200:
    print("Error detail:", res_dtp_outline.text)
else:
    dtp_outline_data = res_dtp_outline.json()
    strokes_outline = dtp_outline_data.get("strokes", [])
    print(f"Outline mode strokes count: {len(strokes_outline)}")
    outline_points = sum(len(s.get("points", [])) for s in strokes_outline)
    print(f"Outline mode total points: {outline_points}")
    print(f"Stats: {dtp_outline_data.get('stats')}")

# 4. Document to plotter - Centerline mode
print("\nCalling document-to-plotter (diagram_vector_mode='centerline')...")
payload_centerline = {
    "document_id": new_doc_id,
    "page_number": 1,
    "options": {
        "diagram_vector_mode": "centerline",
        "auto_fit_bed": True
    }
}
res_dtp_centerline = client.post("/api/pipeline/document-to-plotter", json=payload_centerline)
print("DTP Centerline response:", res_dtp_centerline.status_code)
if res_dtp_centerline.status_code != 200:
    print("Error detail:", res_dtp_centerline.text)
else:
    dtp_centerline_data = res_dtp_centerline.json()
    strokes_centerline = dtp_centerline_data.get("strokes", [])
    print(f"Centerline mode strokes count: {len(strokes_centerline)}")
    centerline_points = sum(len(s.get("points", [])) for s in strokes_centerline)
    print(f"Centerline mode total points: {centerline_points}")
    print(f"Stats: {dtp_centerline_data.get('stats')}")

# 5. Generate G-code with biarcs for Outline mode
if res_dtp_outline.status_code == 200:
    print("\nGenerating G-code with biarcs for Outline mode...")
    gcode_payload = {
        "strokes": strokes_outline,
        "feed_rate": 1200.0,
        "seek_rate": 3000.0,
        "z_safe": 5.0,
        "z_draw": 0.0,
        "enable_biarc": True,
        "biarc_tolerance_mm": 0.05
    }
    res_gcode = client.post("/api/pipeline/generate-gcode", json=gcode_payload)
    print("G-code response:", res_gcode.status_code)
    gcode_data = res_gcode.json()
    gcode_text = gcode_data.get("gcode", "")
    lines = gcode_text.splitlines()
    g2_count = sum(1 for l in lines if l.startswith("G2") or l.startswith("G02"))
    g3_count = sum(1 for l in lines if l.startswith("G3") or l.startswith("G03"))
    g1_count = sum(1 for l in lines if l.startswith("G1") or l.startswith("G01"))
    print(f"G-code lines: {len(lines)}")
    print(f"G1 commands: {g1_count}, G2 (clockwise arc): {g2_count}, G3 (counter-clockwise arc): {g3_count}")
    print(f"Total arc commands: {g2_count + g3_count}")

    # 6. Generate SVG
    print("\nGenerating SVG...")
    svg_payload = {
        "strokes": strokes_outline,
        "page_width_mm": 210.0,
        "page_height_mm": 297.0
    }
    res_svg = client.post("/api/pipeline/generate-svg", json=svg_payload)
    print("SVG response:", res_svg.status_code)
    svg_data = res_svg.json()
    svg_content = svg_data.get("svg", "")
    print(f"SVG length: {len(svg_content)} chars")
    with open(r"storage\documents\live_gear_outline.svg", "w", encoding="utf-8") as f:
        f.write(svg_content)
    print("Saved live SVG to storage\\documents\\live_gear_outline.svg")
