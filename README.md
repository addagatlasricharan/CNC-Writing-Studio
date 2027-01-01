<div align="center">

<img src="docs/images/hero-cnc-studio.jpg" alt="CNC Handwriting Studio — 3D overview of CoreXY pen plotter, ESP32 FluidNC Wi-Fi controller, and studio web interface" width="100%" />

# ✍️ CNC Handwriting Studio

**Convert digital documents, diagrams, and images into humanized physical handwriting on an ESP32 FluidNC pen plotter — 100% locally over your Wi-Fi LAN.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![FluidNC LAN](https://img.shields.io/badge/FluidNC-Local%20Wi--Fi%20ESP32-38bdf8?logo=espressif&logoColor=white)](https://github.com/bdring/FluidNC)
[![Local Only](https://img.shields.io/badge/Cloud%20%2F%20MQTT-None%20(LAN%20Only)-10b981)](#-architecture--local-lan-design)
[![Tests](https://img.shields.io/badge/Tests-Pytest%20Suite-2563eb)](#-automated-testing)

[Features](#-core-features) · [Showcase](#-website-showcase) · [3D Pipeline](#-architecture--local-lan-design) · [Visual Tutorials](#-visual-tutorials) · [Quickstart](#-quickstart) · [API Reference](#-api-reference) · [Safety](#-machine-safety--hardware-status)

</div>

---

## 🖼️ Website Showcase

### Image Vectorizer — Photo to Single-Stroke Vectors
<p align="center">
  <img src="docs/images/showcase-vectorizer-flower.jpg" alt="CNC Handwriting Studio Image Vectorizer showcase: botanical rose photo transforming into glowing single-stroke Bezier curves" width="100%" />
</p>
<p align="center"><sub><i>Illustrative product showcase: convert raster images (like a flower photo) into clean centerline or outline Bezier curves exported as millimeter-accurate SVG and G-code.</i></sub></p>

### Plotter Studio & Document Engine Workspace
<p align="center">
  <img src="docs/images/showcase-studio-workspace.jpg" alt="CNC Handwriting Studio workspace showcase: Document Engine and Plotter Studio with 11 stroke fonts, Bounds Safe validation, and ESP32 Wi-Fi readiness" width="100%" />
</p>
<p align="center"><sub><i>Illustrative product showcase: unified Document Engine &amp; Plotter Studio with 11 single-stroke fonts, pen-up rapid travel visualization, bed-bounds safety validation, and local ESP32 Wi-Fi control.</i></sub></p>

### 🖥️ Studio Interface Gallery

| Image Vectorizer (Flower → Vector) | Text Handwriting (Cursive + Humanizer) |
| :---: | :---: |
| <img src="docs/images/ui-vectorizer-flower.jpg" alt="CNC Handwriting Studio UI — Image Vectorizer mode tracing botanical flower artwork into valid blue plotter strokes" width="100%" /> | <img src="docs/images/ui-text-handwriting.jpg" alt="CNC Handwriting Studio UI — Text Handwriting mode rendering Hershey Script cursive notes with slant and baseline jitter" width="100%" /> |
| <sub><i>`Mode A: Outline` · `Extra High Precision` · `Rosenfeld 3x3 LUT` · `Schneider Cubic Bezier`</i></sub> | <sub><i>`Hershey Script (Cursive)` · `Slant` · `Baseline Jitter` · `Humanize`</i></sub> |

<p align="center">
  <img src="docs/images/ui-toolpath-simulator.jpg" alt="CNC Handwriting Studio UI — Toolpath 2D Simulator showing 62-degree V-Twin engine cutaway centerline strokes, dashed rapid-travel arcs, nozzle crosshair, and Bounds Safe G-code" width="100%" />
</p>
<p align="center"><sub><i>Illustrative UI renders modeled directly on the dark glassmorphic studio layout: `Toolpath 2D Simulator` with live nozzle marker, dashed rapid-travel arcs, playback speed control, and `G2` circular arc G-code output.</i></sub></p>

---

## ✨ Core Features

CNC Handwriting Studio is a modular, commercial-grade **local/LAN** web platform designed to ingest real-world documents, preserve structure and technical graphics, synthesize natural single-stroke handwriting paths, validate machine safety limits, and stream G-code directly to an **ESP32 running FluidNC** over Wi-Fi.

| Module | What It Does | Highlights |
| :--- | :--- | :--- |
| **Document Engine** | Standardized Intermediate Document Representation (IDR) JSON | Supports **PDF**, **DOCX**, **TXT**, **MD**, pasted text, and **PNG/JPG/BMP/TIFF/WEBP** images (legacy binary `.doc`/`.rtf` cleanly rejected with guidance). |
| **PDF & Table Extraction** | PyMuPDF + vector drawing utils + recursive XY-cut | Handles 2/3/asymmetric multi-column layouts, rejects borderless prose misclassified as tables, verifies cross-page table continuation, preserves vector diagrams & matrix brackets. |
| **Word DOCX Parser** | `python-docx` + OpenXML structure inspection | Run-level bold/italic/underline/color/highlight/super/subscript, `<w:hyperlink>` runs, headers/footers, `gridSpan` merged cells, `numbering.xml` lists, per-section page sizes. |
| **TXT & Markdown Parser** | State-machine parser with auto-pagination | UTF-32/UTF-16/UTF-8 BOM detection, headings, decimal subheadings, fenced code blocks, GFM tables, bullet/numbered/alpha/roman lists, verse line breaks, Unicode preservation. |
| **Image & OCR Pipeline** | OpenCV + RapidOCR (ONNX, local zero-binary) | Shared deskew frame across OCR & graphics, EXIF + RGBA white compositing, thin-strip auto-padding, **multi-diagram extraction** (`DIAG_1..N`), grid-ruled table detection, editable OCR correction UI. |
| **Handwriting Renderer** | 11 single-stroke vector fonts + humanizer | Hershey (`simplex`, `script` connected cursive, `serif`) + 8 `mq_pro_*` fonts; local `random.Random(seed)` jitter, baseline wave drift, variable slant, Latin NFKD folding, explicit `unsupported_glyphs` warnings. |
| **Raster-to-Vector & Hybrid** | `ImageVectorizer` + `HybridRegionVectorizer` | Centerline (`zhang_suen` / `rosenfeld`) & outline modes, `bezier` / `rdp` curve fitting, strict `VectorizationConfig(extra="forbid")`, intact diagram switching without double-cropping. |
| **SVG & Raster Export** | Millimeter-exact vector & high-DPI preview | Layered SVG (`page-boundary`, `margin-guidelines`, `rapid-travel`, `handwriting-strokes`), XML-escaped/validated colors, 300/600/800 DPI raster export capped against OOM. |
| **G-Code & Simulator** | Strict pre-flight validation + kinematic parity | Checks work-area bounds & `safe_park_x/y`, single-line `M`/`S` pen-command allowlist, Nearest-Neighbor TSP travel optimization, optional `G2/G3` biarcs, Z-axis & Servo PWM support. |
| **FluidNC Wi-Fi Client** | Direct PC → ESP32 LAN control + Mock mode | HTTP WebUI & raw TCP/Telnet with **128-byte character-counting RX buffer** streaming, strict Grbl/FluidNC frame parser (`WPos`/`WCO`/`Home`/`Door:0`), real-time `\x18` E-stop, offline Mock controller. |

---

## 🧠 Architecture & Local LAN Design

> **Strictly Local / LAN:** All cloud hosting configs have been removed. Your browser talks to the local FastAPI backend (`:8000`), and the backend sends validated G-code directly to your **ESP32 running FluidNC** over the same Wi-Fi network — **no cloud servers, no MQTT brokers, no external telemetry.**

<p align="center">
  <img src="docs/images/features-pipeline-3d.jpg" alt="3D isometric pipeline diagram: Input Documents to IDR JSON to Single-Stroke Vectors to Validated G-Code to ESP32 FluidNC Wi-Fi Plotter" width="100%" />
</p>

```mermaid
flowchart LR
    A["PDF / DOCX / TXT / MD / Image"] --> B["Document Engine\n(PyMuPDF · python-docx · RapidOCR)"]
    B --> C["IDR JSON + Assets\n(Saved Documents Store)"]
    C --> D["Stroke Engine & Vectorizer\n(11 Fonts · Humanizer · Centerline/Outline)"]
    D --> E["SVG & Raster Export\n(Millimeter Scaled · XSS-Safe)"]
    D --> F["G-Code Generator\n(TSP · G2/G3 · Safety Validator)"]
    F --> G["Toolpath Simulator\n(Kinematic Preview & Timing)"]
    F --> H["FluidNC Client\n(Local Wi-Fi HTTP / Telnet)"]
    H --> I["ESP32 + Motor Drivers\n(Physical Pen Plotter)"]
```

---

## 🎓 Visual Tutorials

### Tutorial 1 — Document Engine Workflow (Ingest, Review & Send)

<p align="center">
  <img src="docs/images/tutorial-01-document-engine.jpg" alt="Tutorial 1: Upload or Paste, Extract and Review OCR, Save and Send to Plotter" width="100%" />
</p>

1. **Upload or Paste:** Drag & drop a `PDF`, `DOCX`, `TXT`, `MD`, or `PNG/JPG` image — or paste raw text directly (or click a quick sample fixture).
2. **Extract & Review:** Switch between extracted blocks and split preview, verify multi-column reading order, tables, and preserved diagrams, and fix any OCR mistakes right in the browser.
3. **Save & Send:** Reopen or delete previously uploaded items from the **Saved Documents** panel, then click **Send to Plotter** — actual page dimensions (`width_mm × height_mm`) travel automatically with the page.

### Tutorial 2 — Plotter Studio & FluidNC Wi-Fi (Style, Simulate & Plot)

<p align="center">
  <img src="docs/images/tutorial-02-plotter-fluidnc.jpg" alt="Tutorial 2: Style and Humanize, Simulate and Validate, Stream via Local Wi-Fi to FluidNC" width="100%" />
</p>

4. **Style & Humanize:** Pick from **11 single-stroke fonts** (including connected calligraphic cursive), tune font size, spacing, alignment, slant, and jitter, or switch diagram vectorization between **Centerline (Mode B)** and **Outline (Mode A)**.
5. **Simulate & Validate:** Inspect the millimeter-accurate SVG preview, dashed rapid air-travel overlay, and animated toolpath simulator. Generation aborts safely if any stroke, `safe_park_x/y`, or pen command violates validation rules.
6. **Stream via Local Wi-Fi:** Keep **Mock Mode** enabled for dry runs. When ready for bench testing, enter your ESP32 FluidNC LAN IP & port (`http` port `80` or `telnet` port `23` for 128-byte character-counting streaming). Use **E-Stop** to send the real-time soft-reset byte (`\x18`).

---

## 🚀 Quickstart

### Prerequisites
- **Python 3.11+** (or Docker Desktop for containerized local run)
- A modern browser (Chrome, Edge, Firefox, Safari)
- *(Optional for hardware)* ESP32 running **FluidNC** on the same Wi-Fi network

### Option A — Windows One-Click Launch
```bat
start_servers.bat
```
This opens the FastAPI backend (`http://127.0.0.1:8000`) and static frontend dev server (`http://localhost:3000`). Use `stop_servers.bat` to stop both.

### Option B — Manual Local Run (Windows / Linux / macOS)
```bash
cd backend
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **`http://127.0.0.1:8000/studio`** in your browser (or **`/docs`** for Swagger API explorer).

> **Tip:** To access the studio from another device on the same LAN (e.g., tablet next to your plotter), run with `--host 0.0.0.0`. Default CORS allows `localhost`, `127.0.0.1`, and private RFC-1918 LAN origins (override via `CORS_ORIGINS` if needed).

### Option C — Local Docker Compose
```bash
docker compose up --build
```
Then open **`http://localhost:8000/studio`**.

---

## 🔌 API Reference

### Document Engine (`/api/v1/documents`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/documents/upload` | Upload PDF/DOCX/TXT/MD/image or pasted text |
| `GET` | `/api/v1/documents` | List saved documents |
| `GET` | `/api/v1/documents/{doc_id}` | Get metadata & OCR status |
| `POST` | `/api/v1/documents/{doc_id}/extract` | Run / re-run extraction (`ocr_mode`: `auto` / `force` / `skip`) |
| `GET` | `/api/v1/documents/{doc_id}/content` | Fetch IDR JSON (`IntermediateDocument`) |
| `PUT` | `/api/v1/documents/{doc_id}/content` | Save user/OCR corrections to IDR |
| `GET` | `/api/v1/documents/{doc_id}/raw` | Fetch original uploaded file |
| `GET` | `/api/v1/documents/{doc_id}/pages/{n}/preview` | Render PNG preview of page `n` |
| `POST` | `/api/v1/documents/{doc_id}/send-to-plotter` | Convert stored page directly to strokes, SVG, G-code & sim |
| `DELETE` | `/api/v1/documents/{doc_id}` | Delete document & extracted assets |

### Pipeline & FluidNC (`/api`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/pipeline/end-to-end` | Text → Extracted → Strokes → SVG → G-code → Simulation |
| `POST` | `/api/pipeline/document-to-plotter` | IDR page → Plotter output (supports `native` & `hybrid_crop`) |
| `POST` | `/api/pipeline/vectorize-image` | Base64 or allowlisted image → Centerline/Outline strokes |
| `POST` | `/api/pipeline/render-strokes` | Render strokes from `ExtractedContent` |
| `POST` | `/api/pipeline/generate-svg` | Generate escaped millimeter SVG |
| `POST` | `/api/pipeline/export-raster-png` | Export 300/600/800 DPI PNG (memory-capped) |
| `POST` | `/api/pipeline/generate-gcode` | Safety-validated G-code generation |
| `POST` | `/api/pipeline/simulate` | Kinematic toolpath simulation |
| `GET` / `PUT` | `/api/cnc/config` | Load / persist machine & FluidNC profiles (`storage/machine_profiles.json`) |
| `GET` | `/api/cnc/status` | Live or mock FluidNC status (`Idle`, `Run`, `Hold`, `Alarm`, `Home`, `Door`, `Offline`) |
| `POST` | `/api/cnc/command` | Send single command (`M112` / `\x18` triggers real-time soft-reset) |
| `POST` | `/api/cnc/stream-job` | Strip comments & stream G-code with ack / RX buffer control |

---

## 📁 Project Structure

```text
CNC/
├── frontend/
│   ├── app/studio.js               # Document Engine & Plotter Studio UI controller
│   ├── services/api.js             # Typed-style REST client (same-origin / LAN aware)
│   ├── types/index.ts              # Synced TypeScript interfaces (pipeline + IDR)
│   ├── config.js                   # Local/LAN runtime config (API_BASE_URL: "")
│   ├── index.html                  # Dark glassmorphic studio UI
│   └── index.css                   # Responsive desktop/tablet/mobile styles
├── backend/
│   ├── Dockerfile                  # Optional local container image
│   └── app/
│       ├── api/                    # FastAPI routers (endpoints.py, document_router.py)
│       ├── core/                   # Settings & workspace paths
│       ├── models/                 # Pydantic v2 schemas (pipeline + IDR)
│       ├── services/               # PipelineManager & profile persistence
│       ├── document_processor/     # PDF, DOCX, TXT/MD, Image, OCR, Vectorizer, Plotter gateway
│       ├── renderer/               # 11 single-stroke fonts (Hershey, Cursive, MQ Pro) & StrokeEngine
│       ├── svg_generator/          # Millimeter SVG exporter (color-validated & XML-escaped)
│       ├── gcode_generator/        # Bounds/park/command validator, TSP optimizer & G2/G3 arcs
│       ├── simulator/              # 2D kinematic toolpath simulator
│       └── cnc/                    # FluidNC HTTP/Telnet client & Mock controller
├── docs/
│   ├── ARCHITECTURE.md             # Local/LAN hardware architecture notes
│   └── images/                     # 3D hero, showcase, pipeline & tutorial visuals
├── storage/                        # Runtime documents & machine_profiles.json (gitignored)
├── generated/                      # Output artifacts (gitignored)
├── docker-compose.yml              # Optional local Docker Compose setup
├── start_servers.bat               # Windows dual-server launcher
├── stop_servers.bat                # Windows server stopper
└── README.md
```

---

## 🧪 Verification & Test Summary

The full automated `pytest` suite is kept **local-only (gitignored)** and is intentionally not published to this repository.

Latest local verification results:
- **215 unit & regression tests** covering:
  - PDF, DOCX, TXT, Markdown & image ingestion (multi-column reading order, table extraction & continuation, run-level formatting, hyperlinks, merged cells, Unicode, UTF-16, auto-pagination)
  - OCR normalization & multi-diagram / grid-table segmentation (including RGBA transparent & skewed mixed images)
  - Single-stroke handwriting rendering (all 11 fonts, connected cursive, local RNG determinism, unsupported glyph reporting)
  - Raster-to-vector modes (`zhang_suen`, `rosenfeld`, `bezier`, `rdp`) & intact diagram switching
  - Millimeter SVG export (color validation & XML escaping) & memory-capped raster PNG export
  - G-code validation (bed bounds, `safe_park_x/y`, single-line `M`/`S` command allowlist, TSP optimizer, `G2/G3` arcs, kinematic simulator parity)
  - FluidNC Grbl status parser (non-Grbl rejection, `WCO`/`WPos`/`Home`/`Door:0`), mock E-stop `Alarm` lock, and profile persistence
  - Security checks (`vectorize-image` path allowlist HTTP `403`, consistent invalid `doc_id` HTTP `400`, LAN-only config)
- Initial full run: **213 passed**, **2** edge cases caught by the new regression tests (`parse_grbl_status` non-Grbl tag check and omitting rejected command strings from aborted G-code comments).
- Both edge cases were fixed immediately and re-verified across the 4 affected modules: **30 passed** (`0` failed).
- Frontend JavaScript syntax checks (`node --check` on `config.js`, `services/api.js`, `app/studio.js`): **passed** (exit code `0`).

---

## 🛡️ Machine Safety & Hardware Status

- **Physical Hardware Not Yet Verified:** Live Wi-Fi communication with a physical ESP32 running FluidNC (HTTP WebUI, Telnet TCP streaming, and real-time `\x18` E-stop) has **only** been tested against the built-in mock controller and protocol unit tests. Always perform first motion checks with the pen lifted and `use_mock: true` until verified on your hardware.
- **Unvalidated G-Code Blocked:** Machine-executable G-code is aborted whenever any stroke point or `safe_park_x/y` exceeds `[0, work_area]`, or when `pen_up_command`/`pen_down_command` fails the single-line `M`/`S` command allowlist.
- **Security Hardening:** `vectorize-image` rejects arbitrary `image_path` values outside approved storage/asset/fixture directories (**HTTP 403**); raster PNG export caps dimensions (`≤ 1000 mm`) and pixel budget (`≤ 80M px`); invalid `doc_id` values return **HTTP 400** consistently; SVG colors are validated and XML-escaped.
- **Known OCR Limitation:** RapidOCR ships with a Latin/English-focused recognition model, so accented diacritics may be stripped and non-Latin scripts (Devanagari, CJK) require swapping in a multilingual ONNX model.
