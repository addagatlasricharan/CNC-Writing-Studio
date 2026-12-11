import urllib.request
import json
import uuid

pdf_path = r"C:\Users\addag\.gemini\antigravity\brain\a7fc437a-953d-4699-890f-332fc355d634\.user_uploaded\media_1793545274472_1009a9bd.pdf"
with open(pdf_path, "rb") as f:
    pdf_bytes = f.read()

boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"
body = (
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="file"; filename="unit4.pdf"\r\n'
    f"Content-Type: application/pdf\r\n\r\n"
).encode() + pdf_bytes + f"\r\n--{boundary}--\r\n".encode()

req = urllib.request.Request(
    "http://127.0.0.1:8000/api/v1/documents/upload",
    data=body,
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
)
with urllib.request.urlopen(req) as resp:
    res = json.loads(resp.read().decode())
    print("PDF Upload response:", res)
    doc_id = res["document_id"]

# Extract
extract_req = urllib.request.Request(
    f"http://127.0.0.1:8000/api/v1/documents/{doc_id}/extract",
    data=json.dumps({}).encode(),
    headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(extract_req) as resp:
    extract_res = json.loads(resp.read().decode())
    print("PDF Extract total pages:", len(extract_res.get("pages", [])))

# Send to plotter page 1
plotter_req = urllib.request.Request(
    f"http://127.0.0.1:8000/api/v1/documents/{doc_id}/send-to-plotter?page_number=1",
    data=json.dumps({}).encode(),
    headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(plotter_req) as resp:
    plotter_res = json.loads(resp.read().decode())
    print("PDF Page 1 Plotter response status: SUCCESS!")
    print("Stroke count:", plotter_res.get("rendered", {}).get("stroke_count"))
    print("SVG length:", len(plotter_res.get("svg", {}).get("svg_content", "")))

