# CNC Handwriting Studio

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-19%20passed-brightgreen.svg)]()
[![FluidNC Ready](https://img.shields.io/badge/FluidNC-Wi--Fi%20ESP32-purple.svg)](https://github.com/bdring/FluidNC)

A commercial-grade CNC handwriting and plotting software platform. Ingests PDFs, Word DOCX files, plain text, and scanned images (with OCR & diagram preservation), converts them into a standardized Intermediate Document Representation (IDR), renders authentic humanized handwriting strokes, produces millimeter-accurate vector SVGs, generates safety-validated G-code, and streams directly to ESP32 microcontrollers running **FluidNC** over local Wi-Fi.

---

## 1. System Pipeline Architecture

```
┌──────────────────┐     ┌────────────────────────┐     ┌───────────────────────┐
│ Input Document   │ ──> │  Intermediate Document │ ──> │ Rendered Text/Strokes │
│(PDF/DOCX/TXT/IMG)│     │  Representation (JSON) │     │ (Hershey Single-Stroke│
└──────────────────┘     └────────────────────────┘     └───────────────────────┘
                                                                    │
                                                                    ▼
┌──────────────────┐     ┌────────────────────────┐     ┌───────────────────────┐
│     FluidNC      │ <── │         G-code         │ <── │          SVG          │
│  (ESP32 Wi-Fi)   │     │   (Validated & Opt.)   │     │  (Millimeter Scaled)  │
└──────────────────┘     └────────────────────────┘     └───────────────────────┘
```

1. **Document Processing Engine** (`app/document_processor`):
   - **PDF Parser**: PyMuPDF-based text, heading, table, image, and reading order extraction with scanned page OCR detection.
   - **Word DOCX Parser**: `python-docx` extraction of headings, paragraphs with run formatting (bold, italic, font name/size), bullet and numbered lists, and tables.
   - **TXT & Pasted Text Parser**: State-machine parser extracting Markdown headings, numbered lists, bullet lists, paragraph breaks, and Unicode.
   - **Image & OCR Parser**: OpenCV contour/edge analysis to preserve diagrams/graphics as distinct objects, with text OCR and interactive user correction.
   - **Standardized Intermediate Representation**: Uniform JSON schema (`document_id`, `pages`, `elements`: heading, paragraph, list, table, image, equation, diagram).
2. **Stroke Renderer** (`app/renderer`):
   - Uses single-stroke vector fonts (Hershey Simplex, Script, Serif) — avoids double outlines produced by standard TTF outline fonts.
   - Applies realistic **Humanizer Dynamics**:
     - Baseline drift (sinusoidal + Gaussian drift)
     - Character slant wobbling per word
     - Inter-character micro-spacing jitter
3. **SVG Generator** (`app/svg_generator`):
   - Emits clean, standards-compliant SVG with explicit physical millimeter dimensions (`width="210mm"`, `height="297mm"`).
   - Layered paths: `page-boundary`, `margin-guidelines`, `handwriting-strokes`, and optional `rapid-travel` moves.
4. **G-Code Generator & Safety Optimizer** (`app/gcode_generator`):
   - **Mandatory Safety Rule**: Never generates machine-executable G-code from unvalidated input. Strict bounding box checks against configurable machine work envelope (`work_area_x_max`, `work_area_y_max`).
   - **TSP Travel Optimization**: Greedy Nearest Neighbor stroke reordering reduces pen-up air travel by 50–70%.
   - **Configurable Pen Mechanisms**: Supports Z-axis linear steppers (`G0/G1 Z`) or RC Servo / Spindle PWM (`M3/M5`).
5. **Toolpath Simulator** (`app/simulator`):
   - Reconstructs physical tool motions from G-code instructions.
   - Classifies moves: `RAPID`, `DRAW`, `PEN_UP`, `PEN_DOWN`.
   - Computes real-world drawing distance, rapid air travel, and run times.
6. **FluidNC Wi-Fi Controller** (`app/cnc`):
   - Connects to ESP32 running FluidNC over local Wi-Fi via HTTP REST and Telnet.
   - Real-time status reporting (`?` polling for `Idle`, `Run`, `Alarm`, `MPos`, `WPos`).
   - **Dedicated Mock Controller**: Enables 100% offline development, simulation, and unit testing without requiring physical CNC hardware.

---

## 2. Directory Structure

```
cnc-handwriting-studio/
├── frontend/                     # Modern Dark Glassmorphic Web Studio
│   ├── app/                      # Studio application logic (studio.js)
│   ├── components/               # Modular components
│   ├── services/                 # Browser API client (api.js)
│   ├── hooks/                    # Reusable state helpers
│   ├── types/                    # TypeScript interfaces (index.ts)
│   ├── index.html                # Main Studio UI entry point
│   └── index.css                 # Responsive stylesheet
│
├── backend/                      # Python FastAPI Application
│   ├── app/
│   │   ├── api/                  # API endpoints (/pipeline, /cnc)
│   │   ├── core/                 # Config & settings
│   │   ├── models/               # Pydantic v2 schemas
│   │   ├── services/             # PipelineManager orchestrator
│   │   ├── document_processor/   # Layout & line wrapping
│   │   ├── renderer/             # Hershey fonts & humanizer engine
│   │   ├── svg_generator/        # Millimeter SVG generator
│   │   ├── gcode_generator/      # G-code optimizer & boundary validator
│   │   ├── cnc/                  # FluidNC client & Mock controller
│   │   └── simulator/            # 2D Kinematic toolpath simulator
│   └── tests/                    # Automated Pytest suite
│
├── storage/                      # Machine configuration profiles
├── generated/                    # Output SVGs, G-codes, and logs
├── docs/                         # Master plan & architectural blueprints
├── docker-compose.yml            # Containerized deployment
└── README.md
```

---

## 3. Quickstart & Setup Instructions

### Prerequisites
- Python 3.11+
- Web browser (Chrome, Edge, Firefox, Safari)

### Option A: Local Run (Recommended)
1. **Activate virtual environment**:
   ```bash
   cd backend
   # Windows:
   venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```
2. **Install dependencies** (if setting up fresh):
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the FastAPI server**:
   ```bash
   python -m uvicorn app.main:app --reload --port 8000
   ```
4. **Open the Studio**:
   Navigate to [http://localhost:8000/studio](http://localhost:8000/studio) in your browser.
   - Interactive API documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

### Option B: Docker Compose
```bash
docker-compose up --build
```
Navigate to [http://localhost:8000/studio](http://localhost:8000/studio).

---

## 4. Running Automated Tests

Run the full automated test suite verifying all pipeline stages:
```bash
# From workspace root:
powershell -Command "$env:PYTHONPATH='backend'; backend\venv\Scripts\pytest backend\tests -v"

# Or with virtual environment activated:
pytest backend/tests -v
```

All 19 automated unit and integration tests verify:
- Multi-format ingestion: PDF (PyMuPDF), Word (python-docx), TXT (state machine), and Image (OpenCV diagram preservation)
- Intermediate Document Representation (IDR) standard JSON schema serialization
- Document CRUD and content editing API endpoints (`/api/v1/documents/*`)
- Word wrapping and margin constraint validation
- Single-stroke font rendering and humanizer seed determinism
- G-code out-of-bounds safety rejection and servo commands
- Toolpath simulation, move classification, and time estimation
- FluidNC Grbl real-time status parser and mock controller
- End-to-end API pipeline execution from document to G-code

---

## 5. Machine Configuration & Safety Notes

All CNC machine parameters are configurable through the UI or `storage/machine_profiles.json`:
- **Work Area**: Never set `work_area_x_max` or `work_area_y_max` larger than your physical bed. The validator will automatically reject out-of-bounds coordinates.
- **Mock Mode**: Keep **Mock Mode** enabled when testing layouts or simulating jobs without physical hardware.
- **Hardware Connection**: FluidNC communication connects directly over your local Wi-Fi network without requiring external cloud servers or MQTT brokers.
