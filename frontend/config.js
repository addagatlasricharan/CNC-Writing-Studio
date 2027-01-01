// Runtime configuration for local / LAN operation.
// The platform runs locally on your PC and talks to the ESP32 (FluidNC) over the same Wi-Fi LAN.
// Leave API_BASE_URL as "" to use the local FastAPI origin (http://<host>:8000 or /api proxy).
window.__CNC_CONFIG__ = window.__CNC_CONFIG__ || {
  API_BASE_URL: "",
};
