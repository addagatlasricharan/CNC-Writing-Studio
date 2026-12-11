import httpx
import json

client = httpx.Client(base_url="http://127.0.0.1:8000", timeout=60.0)

old_doc_id = "DOC_05F5842C1F"
new_doc_id = "DOC_ED465D6F9E"

print("="*60)
print(f"Comparing Old ({old_doc_id}) vs New ({new_doc_id})")
print("="*60)

# 1. Extracted Elements
old_content = client.get(f"/api/v1/documents/{old_doc_id}/content").json()
new_content = client.get(f"/api/v1/documents/{new_doc_id}/content").json()

old_elems = old_content['pages'][0]['elements']
new_elems = new_content['pages'][0]['elements']
print(f"\n--- 1. Extracted Elements ---")
print(f"Old document elements: {len(old_elems)}")
print(f"New document elements: {len(new_elems)}")

# 2. Conversion
print(f"\n--- 2. Document-To-Plotter Conversion (Centerline) ---")
payload_centerline_old = {
    "document_id": old_doc_id,
    "page_number": 1,
    "options": {"diagram_vector_mode": "centerline", "auto_fit_bed": True}
}
res_old = client.post("/api/pipeline/document-to-plotter", json=payload_centerline_old).json()

payload_centerline_new = {
    "document_id": new_doc_id,
    "page_number": 1,
    "options": {"diagram_vector_mode": "centerline", "auto_fit_bed": True}
}
res_new = client.post("/api/pipeline/document-to-plotter", json=payload_centerline_new).json()

old_strokes = res_old.get('rendered', {}).get('strokes', [])
new_strokes = res_new.get('rendered', {}).get('strokes', [])

old_pts = sum(len(s) for s in old_strokes)
new_pts = sum(len(s) for s in new_strokes)

print(f"Old doc rendered strokes: {len(old_strokes)}, points: {old_pts}")
print(f"New doc rendered strokes: {len(new_strokes)}, points: {new_pts}")
print(f"Old doc element counts: {res_old.get('element_counts')}")
print(f"New doc element counts: {res_new.get('element_counts')}")

# 3. G-code analysis
def analyze_gcode(gcode_text):
    if isinstance(gcode_text, dict):
        gcode_text = gcode_text.get('gcode', '')
    lines = gcode_text.splitlines()
    g0 = sum(1 for l in lines if l.startswith("G0 ") or l.startswith("G00 "))
    g1 = sum(1 for l in lines if l.startswith("G1 ") or l.startswith("G01 "))
    g2 = sum(1 for l in lines if l.startswith("G2 ") or l.startswith("G02 "))
    g3 = sum(1 for l in lines if l.startswith("G3 ") or l.startswith("G03 "))
    return {
        "total_lines": len(lines),
        "rapid_G0": g0,
        "linear_G1": g1,
        "arc_G2": g2,
        "arc_G3": g3,
        "total_arcs": g2 + g3
    }

print("\n--- 3. G-code Output Analysis ---")
old_gc_stats = analyze_gcode(res_old.get('gcode', {}))
new_gc_stats = analyze_gcode(res_new.get('gcode', {}))
print("Old G-code stats:", old_gc_stats)
print("New G-code stats:", new_gc_stats)

# 4. SVG Analysis & saving
print("\n--- 4. SVG Output Analysis ---")
old_svg_text = res_old.get('svg', {}).get('svg_content', '')
new_svg_text = res_new.get('svg', {}).get('svg_content', '')
print(f"Old SVG size: {len(old_svg_text)} bytes, paths: {old_svg_text.count('<path')}")
print(f"New SVG size: {len(new_svg_text)} bytes, paths: {new_svg_text.count('<path')}")

with open(r"storage\documents\old_centerline.svg", "w", encoding="utf-8") as f:
    f.write(old_svg_text)
with open(r"storage\documents\new_centerline.svg", "w", encoding="utf-8") as f:
    f.write(new_svg_text)
print("Saved old_centerline.svg and new_centerline.svg")

# 5. Outline Mode on New Document
print("\n--- 5. Outline Mode on New Document ---")
payload_outline_new = {
    "document_id": new_doc_id,
    "page_number": 1,
    "options": {"diagram_vector_mode": "outline", "auto_fit_bed": True}
}
res_new_outline = client.post("/api/pipeline/document-to-plotter", json=payload_outline_new).json()
outline_strokes = res_new_outline.get('rendered', {}).get('strokes', [])
outline_pts = sum(len(s) for s in outline_strokes)
outline_gc_stats = analyze_gcode(res_new_outline.get('gcode', {}))
new_outline_svg = res_new_outline.get('svg', {}).get('svg_content', '')
print(f"New Outline strokes: {len(outline_strokes)}, points: {outline_pts}")
print("New Outline G-code stats:", outline_gc_stats)
print(f"New Outline SVG size: {len(new_outline_svg)} bytes, paths: {new_outline_svg.count('<path')}")

with open(r"storage\documents\new_outline.svg", "w", encoding="utf-8") as f:
    f.write(new_outline_svg)
print("Saved new_outline.svg")

# 6. Biarc arc fitting on vectorizer direct test
print("\n--- 6. Direct Biarc arc fitting test ---")
res_biarc_gcode = client.post("/api/pipeline/generate-gcode", json={
    "strokes": outline_strokes,
    "enable_biarc": True,
    "biarc_tolerance_mm": 0.05
}).json()
biarc_gc_stats = analyze_gcode(res_biarc_gcode.get('gcode', ''))
print("Biarc-enabled G-code stats on Outline strokes:", biarc_gc_stats)
