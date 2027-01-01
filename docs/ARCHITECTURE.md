# CNC Handwriting Studio — Local / LAN Architecture

CNC Handwriting Studio operates strictly on your **local PC and Wi-Fi LAN** (no cloud hosting, no MQTT, no external telemetry). The web studio talks to the local FastAPI backend (`:8000`), which generates validated G-code and communicates directly with an **ESP32 running FluidNC** over local Wi-Fi to drive the stepper/servo motors.

## Pipeline

```text
Document (PDF / DOCX / TXT / MD / Image)
  -> DocumentProcessor (IDR JSON)
  -> StrokeEngine (single-stroke fonts + local RNG humanizer)
  -> SVGService (escaped millimeter SVG)
  -> GCodeService (bounds, park, and single-line command safety checks)
  -> ToolpathSimulator (kinematic parity preview)
  -> FluidNCClient (local Wi-Fi HTTP/WebUI or mock controller)
```

## Hardware & LAN Operation

- Set your ESP32 FluidNC IP and port in **Machine Settings**.
- Keep `use_mock: true` until testing against physical hardware.
- Emergency stop sends the FluidNC/Grbl real-time soft-reset byte (`\x18`) rather than waiting in the G-code queue.
- Job streaming uses character-counting RX buffer tracking (128-byte Grbl/FluidNC planner serial buffer budget) over Telnet TCP or line-validated HTTP commands when hardware is connected.
- Physical hardware communication has **not** yet been verified against live ESP32 hardware in this environment.
