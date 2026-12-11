import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_full_pipeline_end_to_end():
    payload = {
        "document": {
            "text": "Hello FluidNC CNC Plotter!\nThis is line two.",
            "format": "raw",
            "layout": {
                "page_width_mm": 210.0,
                "page_height_mm": 297.0,
                "margin_top_mm": 20.0,
                "margin_bottom_mm": 20.0,
                "margin_left_mm": 20.0,
                "margin_right_mm": 20.0,
            }
        },
        "rendering": {
            "style": {
                "font_family": "hershey_simplex",
                "font_size_mm": 5.0,
                "line_spacing_mm": 8.0,
            },
            "humanize": {
                "enabled": True,
                "random_seed": 100,
            }
        },
        "svg": {
            "stroke_color": "#0d3b66",
            "stroke_width_mm": 0.4,
            "show_page_bounds": True,
            "show_margins": True,
        },
        "machine": {
            "profile_name": "Test AxiDraw",
            "work_area_x_max": 300.0,
            "work_area_y_max": 220.0,
            "pen_mechanism": "z_axis",
            "pen_up_z": 5.0,
            "pen_down_z": 0.0,
            "feed_rate_draw": 1500.0,
            "feed_rate_travel": 3000.0,
        }
    }

    response = client.post("/api/pipeline/end-to-end", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "extracted" in data
    assert "rendered" in data
    assert "svg" in data
    assert "gcode" in data
    assert "simulation" in data

    assert data["extracted"]["total_lines"] == 2
    assert data["rendered"]["stroke_count"] > 0
    assert "<svg" in data["svg"]["svg_content"]
    assert data["gcode"]["validation"]["is_valid"] is True
    assert "G21" in data["gcode"]["gcode"]
    assert len(data["simulation"]["segments"]) > 0

def test_cnc_endpoints():
    # Test GET config
    cfg_resp = client.get("/api/cnc/config")
    assert cfg_resp.status_code == 200
    cfg = cfg_resp.json()
    assert "machine" in cfg
    assert "fluidnc" in cfg

    # Test GET status
    status_resp = client.get("/api/cnc/status")
    assert status_resp.status_code == 200
    status = status_resp.json()
    assert status["connected"] is True
    assert status["is_mock"] is True

    # Test Command
    cmd_resp = client.post("/api/cnc/command", json={"command": "$H"})
    assert cmd_resp.status_code == 200
    assert cmd_resp.json()["status"] == "ok"


def test_pipeline_performance_latency_and_memory_stability():
    """
    Stage 6 Acceptance Test:
    Verifies that the complete document-to-plotter pipeline achieves:
    1. Average processing latency < 500 ms per standard page.
    2. Stable memory footprint without runaway leakage.
    """
    import time
    import gc
    import psutil
    import os
    from pathlib import Path
    from app.document_processor.engine import DocumentProcessingEngine
    from app.document_processor.document_to_plotter import DocumentToPlotterConverter, DocumentToPlotterOptions
    from app.models.schemas import MachineSettings

    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    txt_path = fixtures_dir / "sample.txt"
    if not txt_path.exists():
        pytest.skip("sample.txt fixture not available")

    doc_engine = DocumentProcessingEngine()
    converter = DocumentToPlotterConverter()
    machine = MachineSettings(work_area_x_max=300.0, work_area_y_max=220.0, enable_arcs=True)

    with open(txt_path, "rb") as f:
        meta = doc_engine.handle_upload("perf_sample.txt", f.read())

    int_doc = doc_engine.extract(meta.document_id)
    opts = DocumentToPlotterOptions(page_number=1, machine=machine)

    # Warmup
    converter.convert_document(int_doc, opts)
    gc.collect()

    process = psutil.Process(os.getpid())
    rss_start = process.memory_info().rss / (1024 * 1024)

    times_ms = []
    for _ in range(15):
        t0 = time.perf_counter()
        res = converter.convert_document(int_doc, opts)
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)
        del res

    gc.collect()
    rss_end = process.memory_info().rss / (1024 * 1024)
    rss_delta = rss_end - rss_start
    avg_latency = sum(times_ms) / len(times_ms)

    assert avg_latency < 500.0, f"Expected avg latency < 500 ms, got {avg_latency:.1f} ms"
    assert rss_delta <= 15.0, f"Expected RSS delta <= 15 MB, got {rss_delta:.2f} MB"
