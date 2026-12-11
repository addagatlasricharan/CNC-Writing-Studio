import urllib.request
import json

base_url = "http://127.0.0.1:8000"

def get(url):
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        return resp.status, json.loads(resp.read().decode())

def post(url, data=None):
    body = json.dumps(data).encode() if data else b""
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode()
        print(f"HTTPError {e.code}: {err_msg}")
        return e.code, {"error": err_msg}

print("1. Testing CNC config...")
status, cfg = get(f"{base_url}/api/cnc/config")
print("Status:", status, cfg["machine"]["profile_name"])

print("\n2. Loading sample PDF...")
status, doc = post(f"{base_url}/api/v1/documents/load-sample/pdf")
print("Status:", status)
doc_id = doc["document_id"]
print(f"Loaded doc_id: {doc_id}, pages: {len(doc['pages'])}")

print("\n3. Testing /api/pipeline/document-to-plotter...")
payload = {
    "document_id": doc_id,
    "page_number": 1,
}
status, res = post(f"{base_url}/api/pipeline/document-to-plotter", payload)
print("Status:", status)
print("Success!")
print(f"Strokes: {res['rendered']['stroke_count']}")
print(f"SVG length: {len(res['svg']['svg_content'])} bytes")
print(f"GCode lines: {len(res['gcode']['gcode'].splitlines())}")
print(f"Sim segments: {len(res['simulation']['segments'])}")
print(f"Elements: {res['element_counts']}")
print(f"Warnings: {res['warnings']}")

print("\n4. Testing /api/v1/documents/{doc_id}/send-to-plotter...")
status, res = post(f"{base_url}/api/v1/documents/{doc_id}/send-to-plotter?page_number=1")
print("Status:", status)
print("Success! Stroke count:", res['rendered']['stroke_count'])

