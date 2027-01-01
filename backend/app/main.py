import os
import cv2
from fastapi import FastAPI, Request

# Cap OpenCV worker threads so concurrent requests never thrash the CPU/GIL
try:
    cv2.setNumThreads(min(4, os.cpu_count() or 4))
except Exception:
    pass
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.core.config import settings, WORKSPACE_DIR, STORAGE_DIR
from app.api.endpoints import router as api_router
from app.api.document_router import doc_router

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Commercial-grade CNC Handwriting Studio API pipeline (Document -> Strokes -> SVG -> G-code -> FluidNC)",
    version="1.0.0",
)

# Enable CORS restricted to local/LAN origins by default (configure CORS_ORIGINS comma-separated to override)
_cors_env = os.getenv("CORS_ORIGINS", "").strip()
_allowed_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]
_lan_origin_regex = (
    r"^https?://(localhost|127\.0\.0\.1|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})(:\d+)?$"
)

if _allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_credentials="*" not in _allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=_lan_origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/studio") or request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# Include API Routers
app.include_router(api_router, prefix=settings.API_V1_STR)
app.include_router(doc_router, prefix="/api")

# Serve generated artifacts if needed
generated_path = WORKSPACE_DIR / "generated"
if generated_path.exists():
    app.mount("/generated", StaticFiles(directory=str(generated_path)), name="generated")

# Serve document storage assets
doc_storage_path = STORAGE_DIR / "documents"
doc_storage_path.mkdir(parents=True, exist_ok=True)
app.mount("/storage/documents", StaticFiles(directory=str(doc_storage_path)), name="doc_storage")

# Serve frontend static assets if frontend directory exists
frontend_path = WORKSPACE_DIR / "frontend"
if frontend_path.exists():
    app.mount("/studio", StaticFiles(directory=str(frontend_path), html=True), name="frontend")

@app.get("/")
def root(request: Request):
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        return RedirectResponse(url="/studio/")
    return {
        "platform": settings.PROJECT_NAME,
        "status": "online",
        "docs_url": "/docs",
        "studio_url": "/studio",
        "api_url": "/api",
    }

@app.get("/api")
@app.get("/api/")
def api_root():
    return {
        "status": "online",
        "platform": settings.PROJECT_NAME,
        "version": "1.0.0",
        "docs_url": "/docs",
        "redoc_url": "/redoc",
        "studio_url": "/studio",
        "endpoints": {
            "cnc_config": "/api/cnc/config",
            "cnc_status": "/api/cnc/status",
            "cnc_command": "/api/cnc/command",
            "pipeline_end_to_end": "/api/pipeline/end-to-end",
            "vectorize_image": "/api/pipeline/vectorize-image",
            "process_document": "/api/pipeline/process-document",
            "documents_upload": "/api/v1/documents/upload",
        },
    }
