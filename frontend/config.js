// Optional runtime configuration for split frontend + backend hosting (Vercel / Netlify -> Render / Railway).
// Set API_BASE_URL to your deployed backend origin (e.g., "https://your-cnc-backend.onrender.com").
// Keep "" when serving frontend from FastAPI (/studio), local dev (:3000 -> :8000), or using platform /api proxy rewrites.
window.__CNC_CONFIG__ = window.__CNC_CONFIG__ || {
  API_BASE_URL: "",
};
