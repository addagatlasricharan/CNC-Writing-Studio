import urllib.request
import json

base_url = "http://127.0.0.1:8000"

def post(url, data=None):
    body = json.dumps(data).encode() if data else b""
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req) as resp:
        return resp.status, json.loads(resp.read().decode())

samples = ["pdf", "docx", "txt", "image"]

for sample in samples:
    print(f"\n==================== Testing Sample: {sample.upper()} ====================")
    status, doc = post(f"{base_url}/api/v1/documents/load-sample/{sample}")
    doc_id = doc["document_id"]
    print(f"Loaded: doc_id={doc_id}, pages={len(doc['pages'])}, file={doc['filename']}")

    # Convert to plotter
    status, res = post(f"{base_url}/api/pipeline/document-to-plotter", {
        "document_id": doc_id,
        "page_number": 1
    })
    print(f"Status: {status}")
    print(f"  Strokes: {res['rendered']['stroke_count']}")
    print(f"  Points: {res['rendered']['point_count']}")
    print(f"  Bounds: X=[{res['rendered']['bounds']['x_min']}, {res['rendered']['bounds']['x_max']}], Y=[{res['rendered']['bounds']['y_min']}, {res['rendered']['bounds']['y_max']}]")
    print(f"  SVG size: {len(res['svg']['svg_content'])} bytes")
    print(f"  GCode lines: {len(res['gcode']['gcode'].splitlines())}")
    print(f"  Sim segments: {len(res['simulation']['segments'])}")
    print(f"  Elements: {res['element_counts']}")
    print(f"  Warnings: {res['warnings']}")

    # Check bounds safety: within [0, 300] x [0, 220]
    b = res['rendered']['bounds']
    assert 0 <= b['x_min'] <= b['x_max'] <= 300.0, f"X bounds exceeded! {b}"
    assert 0 <= b['y_min'] <= b['y_max'] <= 220.0, f"Y bounds exceeded! {b}"
    print(f"  [PASS] Bed limits verified: {b['x_max']:.1f} <= 300mm, {b['y_max']:.1f} <= 220mm")

print("\nALL SAMPLES PASSED PLOTTER CONVERSION VERIFICATION!")

