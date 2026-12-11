import httpx
import json
import os

BASE_URL = "http://127.0.0.1:8000"
IMAGE_PATH = r"storage\documents\DOC_05F5842C1F\raw.png"

client = httpx.Client(base_url=BASE_URL, timeout=60.0)

print("="*70)
print("LIVE APPLICATION END-TO-END VERIFICATION: GEAR MECHANISM IMAGE")
print("="*70)

# 1. Upload
with open(IMAGE_PATH, "rb") as f:
    files = {"file": ("gear_mechanism.png", f.read(), "image/png")}
    upload_res = client.post("/api/v1/documents/upload", files=files).json()

doc_id = upload_res["document_id"]
print(f"[1] Uploaded successfully: Document ID = {doc_id}")

# 2. Extract
extract_res = client.post(f"/api/v1/documents/{doc_id}/extract").json()
print(f"[2] Extraction completed: Document ID = {extract_res['document_id']}")

# 3. Content inspection
content_res = client.get(f"/api/v1/documents/{doc_id}/content").json()
page = content_res["pages"][0]
elements = page["elements"]
print(f"[3] Content elements extracted: {len(elements)}")
diagrams = [e for e in elements if e["type"] == "diagram"]
texts = [e for e in elements if e["type"] in ("heading", "paragraph")]
print(f"    - Diagrams detected: {len(diagrams)}")
for d in diagrams:
    print(f"      bbox: {d['bbox']}")
print(f"    - Text elements detected: {len(texts)}")
for t in texts:
    print(f"      [{t['type']}] {t['content']!r} at bbox={t['bbox']}")

# 4. Convert Document to Plotter - Outline mode (with Arcs enabled)
print("\n[4] Converting with diagram_vector_mode='outline' & enable_arcs=True...")
dtp_outline = client.post("/api/pipeline/document-to-plotter", json={
    "document_id": doc_id,
    "page_number": 1,
    "options": {
        "diagram_vector_mode": "outline",
        "auto_fit_bed": True,
        "machine": {
            "enable_arcs": True,
            "arc_tolerance_mm": 0.002
        }
    }
}).json()

rendered_outline = dtp_outline["rendered"]
strokes_outline = rendered_outline["strokes"]
gcode_outline = dtp_outline["gcode"]["gcode"]
svg_outline = dtp_outline["svg"]["svg_content"]

# 5. Convert Document to Plotter - Centerline mode (with Arcs enabled)
print("\n[5] Converting with diagram_vector_mode='centerline' & enable_arcs=True...")
dtp_centerline = client.post("/api/pipeline/document-to-plotter", json={
    "document_id": doc_id,
    "page_number": 1,
    "options": {
        "diagram_vector_mode": "centerline",
        "auto_fit_bed": True,
        "machine": {
            "enable_arcs": True,
            "arc_tolerance_mm": 0.002
        }
    }
}).json()

rendered_centerline = dtp_centerline["rendered"]
strokes_centerline = rendered_centerline["strokes"]
gcode_centerline = dtp_centerline["gcode"]["gcode"]
svg_centerline = dtp_centerline["svg"]["svg_content"]

# Metrics helper
def analyze_gcode(gc):
    lines = gc.splitlines()
    g0 = sum(1 for l in lines if l.startswith("G0 ") or l.startswith("G00 "))
    g1 = sum(1 for l in lines if l.startswith("G1 ") or l.startswith("G01 "))
    g2 = sum(1 for l in lines if l.startswith("G2 ") or l.startswith("G02 "))
    g3 = sum(1 for l in lines if l.startswith("G3 ") or l.startswith("G03 "))
    return {
        "lines": len(lines),
        "G0": g0,
        "G1": g1,
        "G2": g2,
        "G3": g3,
        "arcs": g2 + g3
    }

print("\n" + "="*70)
print("FINAL METRICS COMPARISON SUMMARY")
print("="*70)
print(f"OUTLINE MODE:")
print(f"  Strokes: {len(strokes_outline)}, Points: {sum(len(s) for s in strokes_outline)}")
print(f"  Element Counts Rendered: {dtp_outline['element_counts']}")
print(f"  G-code: {analyze_gcode(gcode_outline)}")
print(f"  SVG Size: {len(svg_outline)} bytes")

print(f"\nCENTERLINE MODE:")
print(f"  Strokes: {len(strokes_centerline)}, Points: {sum(len(s) for s in strokes_centerline)}")
print(f"  Element Counts Rendered: {dtp_centerline['element_counts']}")
print(f"  G-code: {analyze_gcode(gcode_centerline)}")
print(f"  SVG Size: {len(svg_centerline)} bytes")

# Save outputs
os.makedirs("storage/documents/verified_output", exist_ok=True)
with open("storage/documents/verified_output/gear_outline.svg", "w", encoding="utf-8") as f:
    f.write(svg_outline)
with open("storage/documents/verified_output/gear_outline.gcode", "w", encoding="utf-8") as f:
    f.write(gcode_outline)
with open("storage/documents/verified_output/gear_centerline.svg", "w", encoding="utf-8") as f:
    f.write(svg_centerline)
with open("storage/documents/verified_output/gear_centerline.gcode", "w", encoding="utf-8") as f:
    f.write(gcode_centerline)

print("\nSaved verified outputs to storage/documents/verified_output/")

