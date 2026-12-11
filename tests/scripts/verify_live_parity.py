import sys
import io
import json
import base64
import urllib.request
import urllib.error
from PIL import Image

sys.stdout.reconfigure(encoding='utf-8')

BASE_URL = 'http://127.0.0.1:8000'

def post_json(path, data):
    url = f"{BASE_URL}{path}"
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )
    with urllib.request.urlopen(req) as resp:
        return resp.status, resp.read()

def get_bytes(path):
    url = f"{BASE_URL}{path}"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        return resp.status, resp.read(), resp.headers

print("--- 1. Testing End-to-End Pipeline with Word Spacing & Seed ---")
text_payload = {
    "document": {
        "text": "CNC Plotter Verification: Precision, Consistency, Quality.",
        "format": "raw",
        "layout": {"page_width_mm": 210.0, "page_height_mm": 297.0, "margin_top_mm": 25.0, "margin_bottom_mm": 25.0, "margin_left_mm": 25.0, "margin_right_mm": 25.0}
    },
    "rendering": {
        "layout": {"page_width_mm": 210.0, "page_height_mm": 297.0, "margin_top_mm": 25.0, "margin_bottom_mm": 25.0, "margin_left_mm": 25.0, "margin_right_mm": 25.0},
        "style": {"font_family": "hershey_simplex", "font_size_mm": 4.5, "line_spacing_mm": 8.0, "letter_spacing_mm": 0.4, "word_spacing_mm": 3.5},
        "humanize": {"enabled": True, "baseline_jitter_mm": 0.15, "character_slant_deg": 5.0, "slant_jitter_deg": 1.5, "spacing_jitter_mm": 0.12, "random_seed": 12345}
    },
    "svg": {"stroke_color": "#0284c7", "stroke_width_mm": 0.35, "show_page_bounds": True, "show_margins": True, "show_rapid_travel": False},
    "machine": {
        "profile_name": "Standard Plotter",
        "work_area_x_max": 300.0,
        "work_area_y_max": 220.0,
        "feed_rate_draw": 1800.0,
        "feed_rate_travel": 3500.0,
        "feed_rate_z": 600.0,
        "pen_mechanism": "z_axis",
        "pen_up_z": 5.0,
        "pen_down_z": 0.0,
        "pen_delay_ms": 50,
        "origin_corner": "top_left",
        "optimize_travel": True
    }
}

status, body = post_json("/api/pipeline/end-to-end", text_payload)
assert status == 200, f"Expected 200, got {status}"
res = json.loads(body.decode('utf-8'))
rendered_strokes = res["rendered"]["strokes"]
stroke_count = res["rendered"]["stroke_count"]
point_count = res["rendered"]["point_count"]
bounds = res["rendered"]["bounds"]
print(f"Pipeline OK: {stroke_count} strokes, {point_count} points, bounds: [{bounds['x_min']:.2f}, {bounds['x_max']:.2f}] x [{bounds['y_min']:.2f}, {bounds['y_max']:.2f}] mm")

print("\n--- 2. Testing Multi-DPI Raster PNG Export (300, 600, 800 DPI) ---")
for dpi in [300, 600, 800]:
    export_payload = {
        "strokes": rendered_strokes,
        "dpi": dpi,
        "stroke_width_mm": 0.35,
        "stroke_color": "#0284c7",
        "show_page_bounds": True,
        "show_margins": True
    }
    status, img_bytes = post_json("/api/pipeline/export-raster-png", export_payload)
    assert status == 200, f"DPI {dpi} export failed"
    img = Image.open(io.BytesIO(img_bytes))
    embedded_dpi = img.info.get("dpi", (None, None))
    print(f"DPI {dpi}: Dimensions = {img.size[0]} x {img.size[1]} px, Embedded DPI in PNG Header = {embedded_dpi}")
    # Verify expected pixel dimensions for 210 x 297 mm
    expected_w = int(round(210.0 * dpi / 25.4))
    expected_h = int(round(297.0 * dpi / 25.4))
    assert img.size == (expected_w, expected_h), f"Expected {(expected_w, expected_h)}, got {img.size}"

print("\n--- 3. Testing Document Plotter Conversion with Custom Margins ---")
# List available documents
status, doc_list_bytes, _ = get_bytes("/api/v1/documents")
doc_list = json.loads(doc_list_bytes.decode('utf-8'))
print(f"Found {len(doc_list)} existing documents in store.")
if doc_list:
    sample_doc_id = doc_list[0]["document_id"]
    print(f"Testing document {sample_doc_id} with margins 15mm...")
    doc_plot_payload = {
        "document_id": sample_doc_id,
        "page_number": 1,
        "options": {
            "font_family": "hershey_sans",
            "diagram_vector_mode": "centerline",
            "target_layout": {
                "page_width_mm": 210.0,
                "page_height_mm": 297.0,
                "margin_left_mm": 15.0,
                "margin_right_mm": 15.0,
                "margin_top_mm": 15.0,
                "margin_bottom_mm": 15.0
            }
        }
    }
    status, doc_plot_body = post_json("/api/pipeline/document-to-plotter", doc_plot_payload)
    assert status == 200
    doc_plot_res = json.loads(doc_plot_body.decode('utf-8'))
    rendered_bounds = doc_plot_res["rendered"]["bounds"]
    print(f"Document {sample_doc_id} converted: {doc_plot_res['rendered']['stroke_count']} strokes")
    print(f"Rendered X bounds: [{rendered_bounds['x_min']:.2f}, {rendered_bounds['x_max']:.2f}] mm (Safe limit: 15.0 to 195.0 mm)")
    assert rendered_bounds['x_max'] <= 195.05, f"Right-edge clipping! x_max = {rendered_bounds['x_max']}"
    assert rendered_bounds['x_min'] >= 14.95, f"Left-edge clipping! x_min = {rendered_bounds['x_min']}"

    # Test Raw Image Endpoint
    status, raw_bytes, raw_headers = get_bytes(f"/api/v1/documents/{sample_doc_id}/raw")
    print(f"Raw document file endpoint status: {status}, content-type: {raw_headers.get('content-type')}, bytes: {len(raw_bytes)}")

print("\n--- 4. Testing Emergency Stop (M112) via CNC Command ---")
status, estop_body = post_json("/api/cnc/command", {"command": "M112"})
assert status == 200
print("Emergency Stop M112 accepted:", estop_body.decode('utf-8'))

print("\n--- ALL VERIFICATION CHECKS PASSED SUCCESSFULLY ---")

